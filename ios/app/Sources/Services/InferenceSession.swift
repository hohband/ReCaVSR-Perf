import Foundation
import UIKit
import os

@MainActor
final class InferenceSession: ObservableObject {
    nonisolated private static let logger = Logger(subsystem: "com.example.recavsr", category: "inference")
    @Published var isRunning = false
    @Published var progress: SRJobProgress?
    @Published var livePreview: SRLivePreview?
    @Published var memoryTier: SRMemoryTier = .lowMem8GB
    @Published var thermalWarning = false
    @Published var lastError: String?
    @Published var lastStatus: String?

    private var cancelled = false
    private var activeContext: OpaquePointer?

    init() {
        detectMemoryTier()
        observeSystemHealth()
    }

    /// Real safe available memory budget on iOS/macOS (prefers tighter Jetsam budget when reported).
    func availableMemoryBytes() -> UInt64 {
        #if RECAVSR_WITH_METAL_C_API
        var profile = RecaVSRDeviceProfile()
        if recavsr_query_device_profile(&profile) == RECAVSR_OK {
            let proc = profile.process_available_bytes
            let rec = profile.recommended_max_working_set_bytes
            if proc > 0 && rec > 0 {
                return min(proc, rec)
            }
            if proc > 0 { return proc }
            if rec > 0 { return rec }
        }
        #endif
        return ProcessInfo.processInfo.physicalMemory
    }

    /// Automatically detects available memory and picks the largest safe 32-aligned tile size.
    func selectMaxSafeTileSize() -> Int {
        let availGiB = Double(availableMemoryBytes()) / (1024.0 * 1024.0 * 1024.0)
        Self.logger.info("availableMemoryGiB=\(availGiB, privacy: .public)")
        if availGiB >= 10.0 {
            return 1024
        } else if availGiB >= 6.0 {
            return 768
        } else if availGiB >= 3.2 {
            return 512
        } else {
            return 384
        }
    }

    /// Pre-flight check returning safe video `(tileSize, kvMaxFrames)` for the given target resolution.
    private func selectVideoProfile(encW: Int, encH: Int, requestedTile: Int) -> (tileSize: Int, kvMaxFrames: UInt32) {
        let safeBudget = Double(availableMemoryBytes()) * 0.70
        let estStreamAndBase = 290.0 * 1024.0 * 1024.0 // 3-slot streamer + Stage 1/2 + codecs
        let candidates: [(Int, UInt32)] = [
            (min(requestedTile, 768), 2),
            (min(requestedTile, 512), 2),
            (min(requestedTile, 512), 0),
            (384, 0),
        ]
        for (ts, kv) in candidates {
            let padW = ImageTilePipeline.alignUp(encW)
            let padH = ImageTilePipeline.alignUp(encH)
            let tw = min(ts, padW)
            let th = min(ts, padH)
            let hwp = Double((tw / 32) * (th / 32))
            let kvBytes = (kv > 0 && tw == padW && th == padH) ? (30.0 * 2.0 * Double(kv) * hwp * 3072.0 * 2.0) : 0.0
            let blendBytes = (tw < padW || th < padH) ? Double(padW * padH * 16) : 0.0
            let actBytes = 6.0 * hwp * 3072.0 * 2.0 * 4.0
            let total = estStreamAndBase + kvBytes + blendBytes + actBytes
            if total <= safeBudget {
                let effectiveKV: UInt32 = (tw == padW && th == padH) ? kv : 0
                return (ts, effectiveKV)
            }
        }
        return (384, 0)
    }

    private func detectMemoryTier() {
        #if RECAVSR_WITH_METAL_C_API
        var profile = RecaVSRDeviceProfile()
        if recavsr_query_device_profile(&profile) == RECAVSR_OK {
            switch profile.tier {
            case RECAVSR_TIER_DESKTOP_MAC: memoryTier = .desktopMac
            case RECAVSR_TIER_BALANCED_12GB: memoryTier = .balanced12GB
            default: memoryTier = .lowMem8GB
            }
            return
        }
        #endif
        let totalGB = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
        if totalGB >= 15.0 {
            memoryTier = .desktopMac
        } else if totalGB >= 10.5 {
            memoryTier = .balanced12GB
        } else {
            memoryTier = .lowMem8GB
        }
    }

    private func observeSystemHealth() {
        NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self else { return }
            let st = ProcessInfo.processInfo.thermalState
            self.thermalWarning = (st == .serious || st == .critical)
        }
        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self else { return }
            #if RECAVSR_WITH_METAL_C_API
            if let ctx = self.activeContext {
                _ = recavsr_trim_memory(ctx)
            }
            #endif
        }
    }

    func cancel() {
        cancelled = true
        #if RECAVSR_WITH_METAL_C_API
        if let ctx = activeContext {
            recavsr_cancel(ctx)
        }
        #endif
    }

    /// Runs REAL 45-layer ReCaVSR Metal inference using overlapping 32-aligned tiles
    /// and 96 px linear feather blending (matching benchmarks/scripts/sr_image_tiled.py).
    /// Reuses a single RecaVSRContext across all tiles to avoid repeated mmap/init overhead.
    func runTiledSuperResolution(
        packageURL: URL,
        inputImage: UIImage,
        scale: SRScale,
        tileSize: Int = 512,
        minOverlap: Int = 128,
        feather: Int = 96,
        previewSingleTile: Bool = false,
        seed: UInt32 = 42
    ) async throws -> (before: UIImage, after: UIImage, elapsed: Double, tileCount: Int, outSize: (w: Int, h: Int)) {
        let manURL = packageURL.deletingLastPathComponent().appendingPathComponent(SRConstants.expectedManifestName)
        guard FileManager.default.fileExists(atPath: manURL.path) else {
            throw NSError(domain: "FrameSharp", code: -2, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.model_incomplete")])
        }

        let srcW = max(1, Int((inputImage.size.width * inputImage.scale).rounded()))
        let srcH = max(1, Int((inputImage.size.height * inputImage.scale).rounded()))
        let plan = ImageTilePipeline.buildPlan(
            inputWidth: srcW,
            inputHeight: srcH,
            scale: scale,
            tileSize: tileSize,
            minOverlap: minOverlap
        )

        // Pre-scale source image right-side-up to target resolution and pad to stride 32.
        guard let scaledRGB = Self.imageToRGB24(inputImage, width: plan.outW, height: plan.outH) else {
            throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.read_image_failed")])
        }
        let paddedRGB = Self.reflectPadRGB24(scaledRGB, width: plan.outW, height: plan.outH, padW: plan.padW, padH: plan.padH)

        // Select tiles: full grid, or the center tile for fast preview verification.
        let activeTiles: [ImageTileSpec]
        if previewSingleTile, !plan.tiles.isEmpty {
            let centerTile = plan.tiles[plan.tiles.count / 2]
            activeTiles = [centerTile]
        } else {
            activeTiles = plan.tiles
        }

        cancelled = false
        isRunning = true
        lastError = nil
        lastStatus = nil
        let startTime = Date()
        let resident = UInt32(memoryTier.defaultResidentLayers)
        let tileCount = activeTiles.count
        let tileW = activeTiles.first?.width ?? min(tileSize, plan.padW)
        let tileH = activeTiles.first?.height ?? min(tileSize, plan.padH)
        let (tileRects, seamBands) = Self.buildTileOverlays(
            tiles: activeTiles,
            outW: plan.outW,
            outH: plan.outH,
            feather: feather
        )
        let initialBasePreview = Self.rgb24ToPreviewImage(scaledRGB, width: plan.outW, height: plan.outH)
        livePreview = SRLivePreview(
            mediaKind: .image,
            baseImage: initialBasePreview,
            progressiveImage: initialBasePreview,
            contentSize: CGSize(width: plan.outW, height: plan.outH),
            tiles: tileRects,
            seamBands: seamBands,
            activeTileIndices: tileCount > 0 ? [0] : [],
            completedTileIndices: [],
            stitchPhase: .processingTiles,
            currentFrameIndex: nil,
            totalFrames: nil
        )

        progress = SRJobProgress(
            stage: L10n.tr("processing.preparing_image"),
            currentStep: 0,
            totalSteps: tileCount * 32,
            fraction: 0.02,
            elapsedSeconds: 0,
            estimatedRemainingSeconds: nil
        )

        defer {
            isRunning = false
            activeContext = nil
            livePreview = nil
        }

        #if RECAVSR_WITH_METAL_C_API
        let result = await Task.detached(priority: .userInitiated) { [weak self] () -> (Int32, [UInt8], (w: Int, h: Int), Double) in
            var cfg = RecaVSRConfig()
            var finalRGB: [UInt8] = []
            var finalSize = (w: plan.outW, h: plan.outH)
            let status: Int32 = packageURL.path.withCString { pPtr in
                manURL.path.withCString { mPtr in
                    cfg.package_path = pPtr
                    cfg.manifest_path = mPtr
                    cfg.resident_layers = resident
                    cfg.spatial_window_h = 22
                    cfg.spatial_window_w = 40
                    cfg.seed = seed

                    var ctx: OpaquePointer?
                    let st = recavsr_create(&cfg, &ctx)
                    if st != RECAVSR_OK || ctx == nil { return st.rawValue }
                    let handle = ctx!
                    defer { recavsr_destroy(handle) }

                    Task { @MainActor in self?.activeContext = handle }

                    final class ProgressBox {
                        weak var session: InferenceSession?
                        let start: Date
                        var tileIdx: Int = 0
                        let tileTotal: Int
                        let activeTiles: [ImageTileSpec]
                        let outW: Int
                        let outH: Int
                        let tileBytes: Int
                        var previewRGB: [UInt8]
                        var outBase: UnsafePointer<UInt8>?
                        init(
                            session: InferenceSession?,
                            start: Date,
                            tileTotal: Int,
                            activeTiles: [ImageTileSpec],
                            outW: Int,
                            outH: Int,
                            tileBytes: Int,
                            initialRGB: [UInt8]
                        ) {
                            self.session = session
                            self.start = start
                            self.tileTotal = tileTotal
                            self.activeTiles = activeTiles
                            self.outW = outW
                            self.outH = outH
                            self.tileBytes = tileBytes
                            self.previewRGB = initialRGB
                        }
                    }
                    let tileBytes = tileW * tileH * 3
                    let box = ProgressBox(
                        session: self,
                        start: startTime,
                        tileTotal: tileCount,
                        activeTiles: activeTiles,
                        outW: plan.outW,
                        outH: plan.outH,
                        tileBytes: tileBytes,
                        initialRGB: scaledRGB
                    )
                    let boxPtr = Unmanaged.passRetained(box).toOpaque()
                    defer { Unmanaged<ProgressBox>.fromOpaque(boxPtr).release() }

                    let cb: RecaVSRProgressCallback = { userData, step, total, stageC, frac in
                        guard let userData else { return }
                        let b = Unmanaged<ProgressBox>.fromOpaque(userData).takeUnretainedValue()
                        let overallFrac = Double(frac)
                        let elapsed = Date().timeIntervalSince(b.start)
                        let eta = (overallFrac > 0.05) ? elapsed * (1.0 - overallFrac) / overallFrac : nil
                        let s = Int(step), tot = Int(total)
                        let rawStage = stageC.map { String(cString: $0) } ?? ""

                        if rawStage == "TileDecodeStart" {
                            let ti = min(max(0, s), max(0, b.tileTotal - 1))
                            let stageText = b.tileTotal > 1
                                ? L10n.tr("processing.tile_progress", ti + 1, b.tileTotal)
                                : L10n.tr("processing.synthesizing_hd")
                            Task { @MainActor in
                                b.session?.progress = SRJobProgress(
                                    stage: stageText,
                                    currentStep: ti + 1,
                                    totalSteps: b.tileTotal,
                                    fraction: overallFrac,
                                    elapsedSeconds: elapsed,
                                    estimatedRemainingSeconds: eta
                                )
                                b.session?.livePreview?.activeTileIndices = [ti]
                                b.session?.livePreview?.stitchPhase = .processingTiles
                            }
                        } else if rawStage == "TileDecodeDone" {
                            let ti = min(max(0, s), max(0, b.tileTotal - 1))
                            var updatedImg: UIImage?
                            if let base = b.outBase, ti < b.activeTiles.count {
                                let spec = b.activeTiles[ti]
                                InferenceSession.compositeTileIntoRGB24(
                                    canvas: &b.previewRGB,
                                    canvasW: b.outW,
                                    canvasH: b.outH,
                                    tileRGB: base.advanced(by: ti * b.tileBytes),
                                    spec: spec
                                )
                                updatedImg = InferenceSession.rgb24ToPreviewImage(b.previewRGB, width: b.outW, height: b.outH)
                            }
                            let stageText = b.tileTotal > 1
                                ? L10n.tr("processing.tile_progress", ti + 1, b.tileTotal)
                                : L10n.tr("processing.synthesizing_hd")
                            Task { @MainActor in
                                b.session?.progress = SRJobProgress(
                                    stage: stageText,
                                    currentStep: ti + 1,
                                    totalSteps: b.tileTotal,
                                    fraction: overallFrac,
                                    elapsedSeconds: elapsed,
                                    estimatedRemainingSeconds: eta
                                )
                                if let updatedImg {
                                    b.session?.livePreview?.progressiveImage = updatedImg
                                }
                                b.session?.livePreview?.completedTileIndices.insert(ti)
                                b.session?.livePreview?.activeTileIndices.remove(ti)
                            }
                        } else {
                            let stageText: String
                            if overallFrac < 0.12 {
                                stageText = L10n.tr("processing.analyzing_image")
                            } else if overallFrac < 0.88 {
                                stageText = L10n.tr("processing.enhancing_details")
                            } else {
                                stageText = L10n.tr("processing.synthesizing_hd")
                            }
                            let activeIdx: Set<Int>
                            if rawStage == "DiT" && b.tileTotal > 1 {
                                activeIdx = [s % b.tileTotal]
                            } else if b.tileTotal > 0 {
                                activeIdx = [0]
                            } else {
                                activeIdx = []
                            }
                            Task { @MainActor in
                                b.session?.progress = SRJobProgress(
                                    stage: stageText,
                                    currentStep: s,
                                    totalSteps: tot,
                                    fraction: overallFrac,
                                    elapsedSeconds: elapsed,
                                    estimatedRemainingSeconds: eta
                                )
                                if b.session?.livePreview?.completedTileIndices.isEmpty == true {
                                    b.session?.livePreview?.activeTileIndices = activeIdx
                                }
                            }
                        }
                        // Thermal-aware brief yield under serious/critical iOS thermal pressure
                        let therm = ProcessInfo.processInfo.thermalState
                        if therm == .serious || therm == .critical {
                            Thread.sleep(forTimeInterval: 0.02)
                        }
                    }

                    // Layer-major multi-tile batch execution (streams each DiT layer ONCE across all tiles).
                    var inFlat = [UInt8]()
                    inFlat.reserveCapacity(tileCount * tileBytes)
                    for spec in activeTiles {
                        inFlat.append(contentsOf: Self.cropTileRGB24(
                            paddedRGB,
                            fullW: plan.padW,
                            fullH: plan.padH,
                            originX: spec.originX,
                            originY: spec.originY,
                            tileW: spec.width,
                            tileH: spec.height
                        ))
                    }
                    var outFlat = [UInt8](repeating: 0, count: tileCount * tileBytes)
                    _ = recavsr_reset_stream(handle, UInt32(tileH), UInt32(tileW), seed)

                    let rSt: RecaVSRStatus = inFlat.withUnsafeBufferPointer { inBuf in
                        outFlat.withUnsafeMutableBufferPointer { outBuf in
                            box.outBase = UnsafePointer(outBuf.baseAddress)
                            defer { box.outBase = nil }
                            var inPtrs: [UnsafePointer<UInt8>?] = (0..<tileCount).map { i in
                                inBuf.baseAddress?.advanced(by: i * tileBytes)
                            }
                            var outPtrs: [UnsafeMutablePointer<UInt8>?] = (0..<tileCount).map { i in
                                outBuf.baseAddress?.advanced(by: i * tileBytes)
                            }
                            return inPtrs.withUnsafeBufferPointer { inArr in
                                outPtrs.withUnsafeBufferPointer { outArr in
                                    recavsr_process_tiles_batch(
                                        handle,
                                        inArr.baseAddress,
                                        UInt32(tileCount),
                                        UInt32(tileH),
                                        UInt32(tileW),
                                        outArr.baseAddress,
                                        cb,
                                        boxPtr
                                    )
                                }
                            }
                        }
                    }
                    if rSt != RECAVSR_OK { return rSt.rawValue }

                    if previewSingleTile, let firstSpec = activeTiles.first {
                        finalSize = (w: firstSpec.width, h: firstSpec.height)
                        finalRGB = Array(outFlat[0..<tileBytes])
                        return RECAVSR_OK.rawValue
                    }

                    if tileCount > 1 {
                        let elapsedBeforeBlend = Date().timeIntervalSince(startTime)
                        Task { @MainActor in
                            self?.progress = SRJobProgress(
                                stage: L10n.tr("processing.stitching_tiles"),
                                currentStep: tileCount,
                                totalSteps: tileCount,
                                fraction: 0.98,
                                elapsedSeconds: elapsedBeforeBlend,
                                estimatedRemainingSeconds: nil
                            )
                            self?.livePreview?.activeTileIndices = []
                            self?.livePreview?.stitchPhase = .stitching(progress: 0.08)
                        }
                    }

                    // GPU-accelerated feather blending (<5 ms, avoids 45 MiB Swift CPU float canvas!)
                    var blendedRGB = [UInt8](repeating: 0, count: plan.outW * plan.outH * 3)
                    let blendSt: RecaVSRStatus = outFlat.withUnsafeBufferPointer { outBuf in
                        var descs: [RecaVSRTileBlendDesc] = activeTiles.enumerated().map { (ti, spec) in
                            RecaVSRTileBlendDesc(
                                rgb: outBuf.baseAddress?.advanced(by: ti * tileBytes),
                                origin_x: UInt32(spec.originX),
                                origin_y: UInt32(spec.originY),
                                tile_w: UInt32(spec.width),
                                tile_h: UInt32(spec.height),
                                blend_l: spec.blendLeft ? 1 : 0,
                                blend_r: spec.blendRight ? 1 : 0,
                                blend_t: spec.blendTop ? 1 : 0,
                                blend_b: spec.blendBottom ? 1 : 0
                            )
                        }
                        return descs.withUnsafeBufferPointer { dArr in
                            blendedRGB.withUnsafeMutableBufferPointer { dstBuf in
                                recavsr_blend_tiles_gpu(
                                    handle,
                                    dArr.baseAddress,
                                    UInt32(tileCount),
                                    UInt32(plan.padW),
                                    UInt32(plan.padH),
                                    UInt32(plan.outW),
                                    UInt32(plan.outH),
                                    UInt32(feather),
                                    dstBuf.baseAddress
                                )
                            }
                        }
                    }
                    if blendSt != RECAVSR_OK { return blendSt.rawValue }
                    finalRGB = blendedRGB
                    return RECAVSR_OK.rawValue
                }
            }
            return (status, finalRGB, finalSize, Date().timeIntervalSince(startTime))
        }.value

        if result.0 == RECAVSR_ERR_CANCELLED.rawValue {
            throw NSError(domain: "FrameSharp", code: -5, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.cancelled")])
        }
        guard result.0 == 0, !result.1.isEmpty else {
            Self.logger.error("image inference failed code=\(result.0, privacy: .public) tile=\(tileW, privacy: .public)x\(tileH, privacy: .public) count=\(tileCount, privacy: .public)")
            if result.0 == RECAVSR_ERR_OOM.rawValue && tileSize > 384 {
                let nextTile = (tileSize > 512) ? 512 : 384
                Self.logger.warning("image OOM -> retrying with tile=\(nextTile, privacy: .public)")
                progress = SRJobProgress(
                    stage: L10n.tr("processing.optimizing_memory"),
                    currentStep: 0,
                    totalSteps: tileCount * 32,
                    fraction: 0.02,
                    elapsedSeconds: Date().timeIntervalSince(startTime),
                    estimatedRemainingSeconds: nil
                )
                return try await runTiledSuperResolution(
                    packageURL: packageURL,
                    inputImage: inputImage,
                    scale: scale,
                    tileSize: nextTile,
                    minOverlap: minOverlap,
                    feather: feather,
                    previewSingleTile: previewSingleTile,
                    seed: seed
                )
            }
            throw NSError(domain: "FrameSharp", code: Int(result.0), userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.process_failed")])
        }

        if previewSingleTile, let first = activeTiles.first {
            let beforeTile = Self.cropTileRGB24(
                paddedRGB,
                fullW: plan.padW,
                fullH: plan.padH,
                originX: first.originX,
                originY: first.originY,
                tileW: first.width,
                tileH: first.height
            )
            guard let bImg = Self.rgb24ToImage(beforeTile, width: first.width, height: first.height),
                  let aImg = Self.rgb24ToImage(result.1, width: result.2.w, height: result.2.h) else {
                throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.output_failed")])
            }
            return (bImg, aImg, result.3, tileCount, result.2)
        }

        guard let bImg = Self.rgb24ToImage(scaledRGB, width: plan.outW, height: plan.outH),
              let aImg = Self.rgb24ToImage(result.1, width: result.2.w, height: result.2.h) else {
            throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.output_failed")])
        }
        if tileCount > 1 && !cancelled {
            let stitchedPreview = Self.rgb24ToPreviewImage(result.1, width: result.2.w, height: result.2.h) ?? aImg
            await animateStitchingTransition(finalPreviewImage: stitchedPreview)
        }
        return (bImg, aImg, result.3, tileCount, result.2)
        #else
        throw NSError(domain: "ReCaVSR", code: -6, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.engine_disabled")])
        #endif
    }

    /// Runs real multi-frame streaming video super-resolution block-by-block
    /// (prefix=21 frames -> body=8 frames with KV-cache) and writes a playable MP4 with audio.
    func runVideoSuperResolution(
        packageURL: URL,
        inputURL: URL,
        scale: SRScale,
        seed: UInt32 = 42
    ) async throws -> (beforeFrame: UIImage, afterFrame: UIImage, outputVideoURL: URL, elapsed: Double, outSize: (w: Int, h: Int), frameCount: Int) {
        let manURL = packageURL.deletingLastPathComponent().appendingPathComponent(SRConstants.expectedManifestName)
        guard FileManager.default.fileExists(atPath: manURL.path) else {
            throw NSError(domain: "FrameSharp", code: -2, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.model_incomplete")])
        }

        let meta = try await VideoStreamPipeline.probeMetadata(url: inputURL)
        let outW = max(2, Int((Double(meta.width) * scale.rawValue).rounded()))
        let outH = max(2, Int((Double(meta.height) * scale.rawValue).rounded()))
        let encW = (outW % 2 == 0) ? outW : outW + 1
        let encH = (outH % 2 == 0) ? outH : outH + 1
        let estTotalFrames = VideoStreamPipeline.estimateFrameCount(durationSec: meta.durationSec, fps: meta.fps)
        let requestedTile = selectMaxSafeTileSize()
        let initial = selectVideoProfile(encW: encW, encH: encH, requestedTile: requestedTile)

        let ladder: [(tileSize: Int, kvMaxFrames: UInt32)] = {
            var list: [(Int, UInt32)] = [initial]
            for opt in [(512, UInt32(0)), (384, UInt32(0))] {
                if !list.contains(where: { $0.0 == opt.0 && $0.1 == opt.1 }) && opt.0 <= initial.tileSize {
                    list.append(opt)
                }
            }
            return list
        }()

        cancelled = false
        isRunning = true
        lastError = nil
        lastStatus = nil
        let startTime = Date()
        let resident = UInt32(memoryTier.defaultResidentLayers)

        defer {
            isRunning = false
            activeContext = nil
            livePreview = nil
        }

        #if RECAVSR_WITH_METAL_C_API
        var lastCode: Int32 = -1
        for (attempt, profile) in ladder.enumerated() {
            let plan = ImageTilePipeline.buildPlan(
                inputWidth: encW,
                inputHeight: encH,
                scale: .x1,
                tileSize: profile.tileSize,
                minOverlap: SRConstants.defaultMinOverlap
            )
            let tileCount = plan.tiles.count
            let tileW = plan.tiles.first?.width ?? min(profile.tileSize, plan.padW)
            let tileH = plan.tiles.first?.height ?? min(profile.tileSize, plan.padH)
            let useSpatialTiling = (tileCount > 1)
            let effectiveKV: UInt32 = useSpatialTiling ? 0 : profile.kvMaxFrames
            let (vidTileRects, vidSeamBands) = Self.buildTileOverlays(
                tiles: plan.tiles,
                outW: encW,
                outH: encH,
                feather: SRConstants.defaultFeather
            )
            livePreview = SRLivePreview(
                mediaKind: .video,
                baseImage: nil,
                progressiveImage: nil,
                contentSize: CGSize(width: encW, height: encH),
                tiles: vidTileRects,
                seamBands: vidSeamBands,
                activeTileIndices: tileCount > 0 ? [0] : [],
                completedTileIndices: [],
                stitchPhase: .processingTiles,
                currentFrameIndex: 0,
                totalFrames: estTotalFrames
            )

            Self.logger.info("video attempt=\(attempt, privacy: .public) size=\(encW, privacy: .public)x\(encH, privacy: .public) tile=\(tileW, privacy: .public)x\(tileH, privacy: .public) count=\(tileCount, privacy: .public) kv=\(effectiveKV, privacy: .public) availMiB=\(self.availableMemoryBytes() / (1024 * 1024), privacy: .public)")

            progress = SRJobProgress(
                stage: attempt == 0 ? L10n.tr("processing.preparing_video") : L10n.tr("processing.optimizing_memory"),
                currentStep: 0,
                totalSteps: estTotalFrames,
                fraction: 0.01,
                elapsedSeconds: Date().timeIntervalSince(startTime),
                estimatedRemainingSeconds: nil
            )

            let reader = try await VideoFrameReader(url: inputURL, targetWidth: encW, targetHeight: encH)
            let writer = try VideoFrameWriter(width: encW, height: encH, fps: Double(meta.fps))

            let result = await Task.detached(priority: .userInitiated) { [weak self] () -> (Int32, [UInt8], [UInt8], Int, Double) in
                var firstBefore: [UInt8] = []
                var firstAfter: [UInt8] = []
                var processedFrames = 0

                let status: Int32 = packageURL.path.withCString { pPtr in
                    manURL.path.withCString { mPtr in
                        var cfg = RecaVSRConfig()
                        cfg.package_path = pPtr
                        cfg.manifest_path = mPtr
                        cfg.resident_layers = resident
                        cfg.spatial_window_h = 22
                        cfg.spatial_window_w = 40
                        cfg.seed = seed

                        var ctx: OpaquePointer?
                        let st = recavsr_create(&cfg, &ctx)
                        if st != RECAVSR_OK || ctx == nil { return st.rawValue }
                        let handle = ctx!
                        defer { recavsr_destroy(handle) }

                        Task { @MainActor in self?.activeContext = handle }
                        recavsr_set_video_kv_frames(handle, effectiveKV)
                        _ = recavsr_reset_stream(handle, UInt32(tileH), UInt32(tileW), seed)

                        final class VideoProgressBox {
                            weak var session: InferenceSession?
                            let start: Date
                            let estTotal: Int
                            var baseFrames: Int = 0
                            var blockValid: Int = 1
                            var tileIdx: Int = 0
                            var tileTotal: Int = 1
                            init(session: InferenceSession?, start: Date, estTotal: Int) {
                                self.session = session
                                self.start = start
                                self.estTotal = max(1, estTotal)
                            }
                        }
                        let box = VideoProgressBox(session: self, start: startTime, estTotal: estTotalFrames)
                        box.tileTotal = tileCount
                        let boxPtr = Unmanaged.passRetained(box).toOpaque()
                        defer { Unmanaged<VideoProgressBox>.fromOpaque(boxPtr).release() }

                        let cb: RecaVSRProgressCallback = { userData, _, _, _, blockFrac in
                            guard let userData else { return }
                            let b = Unmanaged<VideoProgressBox>.fromOpaque(userData).takeUnretainedValue()
                            let tileProg = (Double(b.tileIdx) + Double(blockFrac)) / Double(max(1, b.tileTotal))
                            let done = Double(b.baseFrames) + Double(b.blockValid) * tileProg
                            let overallFrac = min(0.99, max(0.01, done / Double(b.estTotal)))
                            let elapsed = Date().timeIntervalSince(b.start)
                            let eta = (overallFrac > 0.05) ? elapsed * (1.0 - overallFrac) / overallFrac : nil
                            let shownFrame = min(b.estTotal, Int(done.rounded()))
                            let tot = b.estTotal
                            Task { @MainActor in
                                b.session?.progress = SRJobProgress(
                                    stage: L10n.tr("processing.enhancing_video_frames", shownFrame, tot),
                                    currentStep: shownFrame,
                                    totalSteps: tot,
                                    fraction: overallFrac,
                                    elapsedSeconds: elapsed,
                                    estimatedRemainingSeconds: eta
                                )
                            }
                            let therm = ProcessInfo.processInfo.thermalState
                            if therm == .serious || therm == .critical {
                                Thread.sleep(forTimeInterval: 0.03)
                            }
                        }

                        let tileFrameBytes = tileW * tileH * 3
                        var isPrefix = true
                        while true {
                            if let selfRef = self {
                                var isCanc = false
                                let sem = DispatchSemaphore(value: 0)
                                Task { @MainActor in
                                    isCanc = selfRef.cancelled
                                    sem.signal()
                                }
                                sem.wait()
                                if isCanc {
                                    reader.cancel()
                                    return RECAVSR_ERR_CANCELLED.rawValue
                                }
                            }

                            let blockFrames = isPrefix ? SRConstants.prefixRGBFrames : SRConstants.bodyRGBFrames
                            var validFrames: [[UInt8]] = []
                            validFrames.reserveCapacity(blockFrames)
                            for _ in 0..<blockFrames {
                                if let f = reader.nextFrameRGB24() {
                                    validFrames.append(f)
                                } else {
                                    break
                                }
                            }
                            if validFrames.isEmpty { break }

                            if isPrefix && firstBefore.isEmpty {
                                firstBefore = validFrames[0]
                            }

                            let validCount = validFrames.count
                            box.baseFrames = processedFrames
                            box.blockValid = validCount

                            // Publish current input frame for live processing preview
                            let blockStartFrame = processedFrames + 1
                            let frameBeforePreview = Self.rgb24ToPreviewImage(validFrames[0], width: encW, height: encH)
                            Task { @MainActor in
                                self?.livePreview?.baseImage = frameBeforePreview
                                self?.livePreview?.progressiveImage = frameBeforePreview
                                self?.livePreview?.currentFrameIndex = blockStartFrame
                                self?.livePreview?.completedTileIndices = []
                                self?.livePreview?.activeTileIndices = [0]
                                self?.livePreview?.stitchPhase = .processingTiles
                            }

                            if !useSpatialTiling {
                                box.tileIdx = 0
                                var inBatch = [UInt8]()
                                inBatch.reserveCapacity(blockFrames * tileFrameBytes)
                                for i in 0..<blockFrames {
                                    let src = (i < validCount) ? validFrames[i] : validFrames.last!
                                    inBatch.append(contentsOf: Self.reflectPadRGB24(src, width: encW, height: encH, padW: plan.padW, padH: plan.padH))
                                }
                                var outBatch = [UInt8](repeating: 0, count: validCount * tileFrameBytes)
                                let bSt: RecaVSRStatus = inBatch.withUnsafeBufferPointer { inBuf in
                                    outBatch.withUnsafeMutableBufferPointer { outBuf in
                                        recavsr_process_video_block(
                                            handle,
                                            inBuf.baseAddress,
                                            UInt32(blockFrames),
                                            UInt32(tileH),
                                            UInt32(tileW),
                                            UInt32(validCount),
                                            outBuf.baseAddress,
                                            cb,
                                            boxPtr
                                        )
                                    }
                                }
                                if bSt != RECAVSR_OK { return bSt.rawValue }

                                var lastEnhancedPreview: UIImage?
                                for fi in 0..<validCount {
                                    let start = fi * tileFrameBytes
                                    let cropped = Self.cropTileRGB24(
                                        Array(outBatch[start..<(start + tileFrameBytes)]),
                                        fullW: plan.padW,
                                        fullH: plan.padH,
                                        originX: 0,
                                        originY: 0,
                                        tileW: encW,
                                        tileH: encH
                                    )
                                    if isPrefix && fi == 0 && firstAfter.isEmpty {
                                        firstAfter = cropped
                                    }
                                    if fi == validCount - 1 {
                                        lastEnhancedPreview = Self.rgb24ToPreviewImage(cropped, width: encW, height: encH)
                                    }
                                    do {
                                        try writer.appendRGB24(cropped)
                                    } catch {
                                        Self.logger.error("VideoFrameWriter append failed: \(error.localizedDescription, privacy: .public)")
                                        return -101
                                    }
                                }
                                let blockEndFrame = processedFrames + validCount
                                Task { @MainActor in
                                    if let lastEnhancedPreview {
                                        self?.livePreview?.progressiveImage = lastEnhancedPreview
                                    }
                                    self?.livePreview?.currentFrameIndex = blockEndFrame
                                    self?.livePreview?.completedTileIndices = [0]
                                    self?.livePreview?.activeTileIndices = []
                                }
                            } else {
                                // Spatial tiling per video block with deterministic coordinate-bound seed & GPU feather blend
                                let paddedFrames = validFrames.map {
                                    Self.reflectPadRGB24($0, width: encW, height: encH, padW: plan.padW, padH: plan.padH)
                                }
                                var tileOutputs = [[UInt8]](repeating: [], count: tileCount)
                                var framePreviewRGB = validFrames[0]
                                for (ti, spec) in plan.tiles.enumerated() {
                                    box.tileIdx = ti
                                    Task { @MainActor in
                                        self?.livePreview?.activeTileIndices = [ti]
                                        self?.livePreview?.stitchPhase = .processingTiles
                                    }
                                    let tileSeed = seed &+ UInt32(spec.row * 7919 + spec.col * 104729)
                                    _ = recavsr_reset_stream(handle, UInt32(tileH), UInt32(tileW), tileSeed)

                                    var inBatch = [UInt8]()
                                    inBatch.reserveCapacity(blockFrames * tileFrameBytes)
                                    for i in 0..<blockFrames {
                                        let src = (i < validCount) ? paddedFrames[i] : paddedFrames.last!
                                        inBatch.append(contentsOf: Self.cropTileRGB24(
                                            src,
                                            fullW: plan.padW,
                                            fullH: plan.padH,
                                            originX: spec.originX,
                                            originY: spec.originY,
                                            tileW: spec.width,
                                            tileH: spec.height
                                        ))
                                    }
                                    var outBatch = [UInt8](repeating: 0, count: validCount * tileFrameBytes)
                                    let bSt: RecaVSRStatus = inBatch.withUnsafeBufferPointer { inBuf in
                                        outBatch.withUnsafeMutableBufferPointer { outBuf in
                                            recavsr_process_video_block(
                                                handle,
                                                inBuf.baseAddress,
                                                UInt32(blockFrames),
                                                UInt32(tileH),
                                                UInt32(tileW),
                                                UInt32(validCount),
                                                outBuf.baseAddress,
                                                cb,
                                                boxPtr
                                            )
                                        }
                                    }
                                    if bSt != RECAVSR_OK { return bSt.rawValue }
                                    tileOutputs[ti] = outBatch

                                    // Progressive tile reveal for the current video block frame
                                    outBatch.withUnsafeBufferPointer { ob in
                                        if let base = ob.baseAddress {
                                            Self.compositeTileIntoRGB24(
                                                canvas: &framePreviewRGB,
                                                canvasW: encW,
                                                canvasH: encH,
                                                tileRGB: base,
                                                spec: spec
                                            )
                                        }
                                    }
                                    let partialFrameImg = Self.rgb24ToPreviewImage(framePreviewRGB, width: encW, height: encH)
                                    Task { @MainActor in
                                        if let partialFrameImg {
                                            self?.livePreview?.progressiveImage = partialFrameImg
                                        }
                                        self?.livePreview?.completedTileIndices.insert(ti)
                                        self?.livePreview?.activeTileIndices.remove(ti)
                                    }
                                }

                                // Trigger stitching pulse while blending spatial tiles for this block
                                Task { @MainActor in
                                    self?.livePreview?.activeTileIndices = []
                                    self?.livePreview?.stitchPhase = .stitching(progress: 0.35)
                                }

                                // Blend each valid frame across all spatial tiles on GPU and write immediately
                                let outFrameBytes = encW * encH * 3
                                var lastBlendedPreview: UIImage?
                                for fi in 0..<validCount {
                                    var blended = [UInt8](repeating: 0, count: outFrameBytes)
                                    let frameOff = fi * tileFrameBytes
                                    let sliceHolders: [[UInt8]] = tileOutputs.map { Array($0[frameOff..<(frameOff + tileFrameBytes)]) }
                                    let blendSt: RecaVSRStatus = blended.withUnsafeMutableBufferPointer { dstBuf in
                                        var descs: [RecaVSRTileBlendDesc] = []
                                        descs.reserveCapacity(tileCount)
                                        return Self.withPinnedByteSlices(sliceHolders) { ptrs in
                                            for (ti, spec) in plan.tiles.enumerated() {
                                                descs.append(RecaVSRTileBlendDesc(
                                                    rgb: ptrs[ti],
                                                    origin_x: UInt32(spec.originX),
                                                    origin_y: UInt32(spec.originY),
                                                    tile_w: UInt32(spec.width),
                                                    tile_h: UInt32(spec.height),
                                                    blend_l: spec.blendLeft ? 1 : 0,
                                                    blend_r: spec.blendRight ? 1 : 0,
                                                    blend_t: spec.blendTop ? 1 : 0,
                                                    blend_b: spec.blendBottom ? 1 : 0
                                                ))
                                            }
                                            return descs.withUnsafeBufferPointer { dArr in
                                                recavsr_blend_tiles_gpu(
                                                    handle,
                                                    dArr.baseAddress,
                                                    UInt32(tileCount),
                                                    UInt32(plan.padW),
                                                    UInt32(plan.padH),
                                                    UInt32(encW),
                                                    UInt32(encH),
                                                    UInt32(SRConstants.defaultFeather),
                                                    dstBuf.baseAddress
                                                )
                                            }
                                        }
                                    }
                                    if blendSt != RECAVSR_OK { return blendSt.rawValue }
                                    if isPrefix && fi == 0 && firstAfter.isEmpty {
                                        firstAfter = blended
                                    }
                                    if fi == validCount - 1 {
                                        lastBlendedPreview = Self.rgb24ToPreviewImage(blended, width: encW, height: encH)
                                    }
                                    do {
                                        try writer.appendRGB24(blended)
                                    } catch {
                                        Self.logger.error("VideoFrameWriter append failed: \(error.localizedDescription, privacy: .public)")
                                        return -101
                                    }
                                }
                                let blockEndFrame = processedFrames + validCount
                                Task { @MainActor in
                                    if let lastBlendedPreview {
                                        self?.livePreview?.progressiveImage = lastBlendedPreview
                                    }
                                    self?.livePreview?.currentFrameIndex = blockEndFrame
                                    self?.livePreview?.stitchPhase = .stitching(progress: 0.9)
                                }
                            }

                            processedFrames += validCount
                            isPrefix = false
                        }

                        return processedFrames > 0 ? RECAVSR_OK.rawValue : RECAVSR_ERR_INVALID_ARG.rawValue
                    }
                }
                return (status, firstBefore, firstAfter, processedFrames, Date().timeIntervalSince(startTime))
            }.value

            if result.0 == RECAVSR_ERR_CANCELLED.rawValue {
                reader.cancel()
                try? FileManager.default.removeItem(at: writer.outputURL)
                throw NSError(domain: "FrameSharp", code: -5, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.cancelled")])
            }

            if result.0 == 0 && result.3 > 0 {
                progress = SRJobProgress(
                    stage: L10n.tr("processing.muxing_video"),
                    currentStep: result.3,
                    totalSteps: result.3,
                    fraction: 0.99,
                    elapsedSeconds: result.4,
                    estimatedRemainingSeconds: nil
                )
                try await writer.finish()
                let finalVideoURL = try await VideoStreamPipeline.muxAudio(from: inputURL, into: writer.outputURL)
                guard let bImg = Self.rgb24ToImage(result.1, width: encW, height: encH),
                      let aImg = Self.rgb24ToImage(result.2, width: encW, height: encH) else {
                    throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.output_failed")])
                }
                return (bImg, aImg, finalVideoURL, Date().timeIntervalSince(startTime), (encW, encH), result.3)
            }

            // Failure: clean up partial temp MP4 and retry if OOM and lower rung remains
            reader.cancel()
            try? FileManager.default.removeItem(at: writer.outputURL)
            lastCode = result.0
            Self.logger.error("video attempt=\(attempt, privacy: .public) failed code=\(result.0, privacy: .public)")
            if result.0 != RECAVSR_ERR_OOM.rawValue {
                break
            }
        }
        Self.logger.error("video exhausted retries lastCode=\(lastCode, privacy: .public)")
        throw NSError(domain: "FrameSharp", code: Int(lastCode), userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_process_failed")])
        #else
        throw NSError(domain: "FrameSharp", code: -6, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.engine_disabled")])
        #endif
    }

    nonisolated private static func withPinnedByteSlices<R>(
        _ arrays: [[UInt8]],
        body: ([UnsafePointer<UInt8>?]) -> R
    ) -> R {
        var ptrs = [UnsafePointer<UInt8>?](repeating: nil, count: arrays.count)
        func recurse(_ idx: Int) -> R {
            if idx == arrays.count {
                return body(ptrs)
            }
            return arrays[idx].withUnsafeBufferPointer { buf in
                ptrs[idx] = buf.baseAddress
                return recurse(idx + 1)
            }
        }
        return recurse(0)
    }

    nonisolated static func reflectPadRGB24(_ src: [UInt8], width: Int, height: Int, padW: Int, padH: Int) -> [UInt8] {
        if padW == width && padH == height { return src }
        var dst = [UInt8](repeating: 0, count: padW * padH * 3)
        for y in 0..<padH {
            let sy = (y < height) ? y : max(0, 2 * height - 2 - y)
            for x in 0..<padW {
                let sx = (x < width) ? x : max(0, 2 * width - 2 - x)
                let si = (sy * width + sx) * 3
                let di = (y * padW + x) * 3
                dst[di + 0] = src[si + 0]
                dst[di + 1] = src[si + 1]
                dst[di + 2] = src[si + 2]
            }
        }
        return dst
    }

    nonisolated static func cropTileRGB24(
        _ src: [UInt8],
        fullW: Int,
        fullH: Int,
        originX: Int,
        originY: Int,
        tileW: Int,
        tileH: Int
    ) -> [UInt8] {
        var dst = [UInt8](repeating: 0, count: tileW * tileH * 3)
        let rowBytes = tileW * 3
        for y in 0..<tileH {
            let sy = min(max(0, originY + y), fullH - 1)
            let sx = min(max(0, originX), fullW - 1)
            let copyW = max(0, min(tileW, fullW - sx))
            let srcStart = (sy * fullW + sx) * 3
            let dstStart = y * rowBytes
            if copyW > 0 {
                dst[dstStart..<(dstStart + copyW * 3)] = src[srcStart..<(srcStart + copyW * 3)]
            }
        }
        return dst
    }

    /// Runs REAL 45-layer ReCaVSR Metal inference (LQ4xProj -> DiT 30L W8A16-G128 -> FlashDecoder-S 12+2L)
    /// on an input UIImage and returns (beforeResizedUIImage, realModelOutputUIImage, elapsedSeconds).
    func runRealSuperResolution(
        packageURL: URL,
        inputImage: UIImage,
        targetWidth: Int,
        targetHeight: Int,
        seed: UInt32 = 42
    ) async throws -> (before: UIImage, after: UIImage, elapsed: Double) {
        let manURL = packageURL.deletingLastPathComponent().appendingPathComponent(SRConstants.expectedManifestName)
        guard FileManager.default.fileExists(atPath: manURL.path) else {
            throw NSError(domain: "FrameSharp", code: -2, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.model_incomplete")])
        }

        let pw = ImageTilePipeline.alignUp(targetWidth)
        let ph = ImageTilePipeline.alignUp(targetHeight)
        guard let inputRGB = Self.imageToRGB24(inputImage, width: pw, height: ph),
              let beforeImg = Self.rgb24ToImage(inputRGB, width: pw, height: ph) else {
            throw NSError(domain: "ReCaVSR", code: -1, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.pixel_convert_failed")])
        }

        cancelled = false
        isRunning = true
        lastError = nil
        lastStatus = nil
        let startTime = Date()
        let resident = UInt32(memoryTier.defaultResidentLayers)

        progress = SRJobProgress(
            stage: L10n.tr("processing.loading_model"),
            currentStep: 0,
            totalSteps: 32,
            fraction: 0.02,
            elapsedSeconds: 0,
            estimatedRemainingSeconds: nil
        )

        defer {
            isRunning = false
            activeContext = nil
            livePreview = nil
        }

        #if RECAVSR_WITH_METAL_C_API
        let result = await Task.detached(priority: .userInitiated) { [weak self] () -> (Int32, [UInt8], Double) in
            var outRGB = [UInt8](repeating: 0, count: pw * ph * 3)
            var cfg = RecaVSRConfig()
            let status: Int32 = packageURL.path.withCString { pPtr in
                manURL.path.withCString { mPtr in
                    cfg.package_path = pPtr
                    cfg.manifest_path = mPtr
                    cfg.resident_layers = resident
                    cfg.spatial_window_h = 22
                    cfg.spatial_window_w = 40
                    cfg.seed = seed

                    var ctx: OpaquePointer?
                    let st = recavsr_create(&cfg, &ctx)
                    if st != RECAVSR_OK || ctx == nil {
                        return st.rawValue
                    }
                    let handle = ctx!
                    defer { recavsr_destroy(handle) }

                    Task { @MainActor in
                        self?.activeContext = handle
                    }

                    _ = recavsr_reset_stream(handle, UInt32(ph), UInt32(pw), seed)

                    final class ProgressBox {
                        weak var session: InferenceSession?
                        let start: Date
                        init(session: InferenceSession?, start: Date) {
                            self.session = session
                            self.start = start
                        }
                    }
                    let box = ProgressBox(session: self, start: startTime)
                    let boxPtr = Unmanaged.passRetained(box).toOpaque()
                    defer { Unmanaged<ProgressBox>.fromOpaque(boxPtr).release() }

                    let cb: RecaVSRProgressCallback = { userData, step, total, stageC, frac in
                        guard let userData else { return }
                        let b = Unmanaged<ProgressBox>.fromOpaque(userData).takeUnretainedValue()
                        let stageStr = stageC.map { String(cString: $0) } ?? "DiT"
                        let elapsed = Date().timeIntervalSince(b.start)
                        let eta = (frac > 0.08) ? elapsed * (1.0 - Double(frac)) / Double(frac) : nil
                        let s = Int(step), t = Int(total), f = Double(frac)
                        Task { @MainActor in
                            b.session?.progress = SRJobProgress(
                                stage: "\(stageStr) \(s)/\(t)",
                                currentStep: s,
                                totalSteps: t,
                                fraction: f,
                                elapsedSeconds: elapsed,
                                estimatedRemainingSeconds: eta
                            )
                        }
                    }

                    return inputRGB.withUnsafeBufferPointer { inPtr in
                        outRGB.withUnsafeMutableBufferPointer { outPtr in
                            recavsr_process_video_block(
                                handle,
                                inPtr.baseAddress,
                                1,
                                UInt32(ph),
                                UInt32(pw),
                                1,
                                outPtr.baseAddress,
                                cb,
                                boxPtr
                            ).rawValue
                        }
                    }
                }
            }
            return (status, outRGB, Date().timeIntervalSince(startTime))
        }.value

        if result.0 == RECAVSR_ERR_CANCELLED.rawValue {
            throw NSError(domain: "ReCaVSR", code: -5, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.cancelled")])
        }
        guard result.0 == 0, let afterImg = Self.rgb24ToImage(result.1, width: pw, height: ph) else {
            throw NSError(domain: "ReCaVSR", code: Int(result.0), userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.metal_failed", result.0)])
        }
        return (beforeImg, afterImg, result.2)
        #else
        throw NSError(domain: "ReCaVSR", code: -6, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.engine_disabled")])
        #endif
    }

    static func imageToRGB24(_ image: UIImage, width: Int, height: Int) -> [UInt8]? {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                data: &rgba,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
              ) else { return nil }
        ctx.interpolationQuality = .high
        // UIImage.draw uses top-left origin whereas raw CGContext uses bottom-left origin.
        // Flip the CTM vertically so the RGB24 buffer is right-side-up (matches PyTorch / Metal).
        ctx.translateBy(x: 0, y: CGFloat(height))
        ctx.scaleBy(x: 1, y: -1)
        UIGraphicsPushContext(ctx)
        image.draw(in: CGRect(x: 0, y: 0, width: width, height: height))
        UIGraphicsPopContext()

        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb[i * 3 + 0] = rgba[i * 4 + 0]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return rgb
    }

    /// Smoothly steps the tile-stitching seam animation from 0.1 -> 1.0 before revealing final result.
    private func animateStitchingTransition(finalPreviewImage: UIImage?) async {
        if let finalPreviewImage {
            livePreview?.progressiveImage = finalPreviewImage
        }
        livePreview?.activeTileIndices = []
        let steps = 18
        for i in 1...steps {
            if cancelled { return }
            let p = Double(i) / Double(steps)
            livePreview?.stitchPhase = .stitching(progress: p)
            try? await Task.sleep(nanoseconds: 45_000_000) // ~0.81s total
        }
        livePreview?.stitchPhase = .completed
    }

    nonisolated static func buildTileOverlays(
        tiles: [ImageTileSpec],
        outW: Int,
        outH: Int,
        feather: Int
    ) -> ([SRTileRect], [SRSeamBand]) {
        guard outW > 0, outH > 0 else { return ([], []) }
        let fw = CGFloat(outW)
        let fh = CGFloat(outH)
        var rects: [SRTileRect] = []
        var seams: [SRSeamBand] = []
        rects.reserveCapacity(tiles.count)

        for (idx, spec) in tiles.enumerated() {
            let x0 = max(0, min(outW, spec.originX))
            let y0 = max(0, min(outH, spec.originY))
            let x1 = max(x0, min(outW, spec.originX + spec.width))
            let y1 = max(y0, min(outH, spec.originY + spec.height))
            let nr = CGRect(
                x: CGFloat(x0) / fw,
                y: CGFloat(y0) / fh,
                width: CGFloat(x1 - x0) / fw,
                height: CGFloat(y1 - y0) / fh
            )
            rects.append(
                SRTileRect(
                    id: idx,
                    row: spec.row,
                    col: spec.col,
                    normalizedRect: nr,
                    blendLeft: spec.blendLeft,
                    blendRight: spec.blendRight,
                    blendTop: spec.blendTop,
                    blendBottom: spec.blendBottom
                )
            )
            if spec.blendLeft {
                let bandW = CGFloat(min(feather, x1 - x0)) / fw
                seams.append(
                    SRSeamBand(
                        id: "v_\(spec.row)_\(spec.col)",
                        isVertical: true,
                        normalizedRect: CGRect(x: nr.minX, y: nr.minY, width: max(0.008, bandW), height: nr.height)
                    )
                )
            }
            if spec.blendTop {
                let bandH = CGFloat(min(feather, y1 - y0)) / fh
                seams.append(
                    SRSeamBand(
                        id: "h_\(spec.row)_\(spec.col)",
                        isVertical: false,
                        normalizedRect: CGRect(x: nr.minX, y: nr.minY, width: nr.width, height: max(0.008, bandH))
                    )
                )
            }
        }
        return (rects, seams)
    }

    nonisolated static func compositeTileIntoRGB24(
        canvas: inout [UInt8],
        canvasW: Int,
        canvasH: Int,
        tileRGB: UnsafePointer<UInt8>,
        spec: ImageTileSpec
    ) {
        guard spec.originX >= 0, spec.originY >= 0,
              canvasW > 0, canvasH > 0,
              canvas.count >= canvasW * canvasH * 3 else { return }
        let maxY = min(spec.height, canvasH - spec.originY)
        let maxX = min(spec.width, canvasW - spec.originX)
        guard maxY > 0, maxX > 0 else { return }
        let copyBytes = maxX * 3
        canvas.withUnsafeMutableBytes { dstRaw in
            guard let dstBase = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for y in 0..<maxY {
                let dstRow = dstBase.advanced(by: ((spec.originY + y) * canvasW + spec.originX) * 3)
                let srcRow = tileRGB.advanced(by: y * spec.width * 3)
                memcpy(dstRow, srcRow, copyBytes)
            }
        }
    }

    /// Fast downsampled preview UIImage (caps long edge at `maxEdge` for low-latency, low-RAM UI updates).
    nonisolated static func rgb24ToPreviewImage(
        _ rgb: [UInt8],
        width: Int,
        height: Int,
        maxEdge: Int = 1280
    ) -> UIImage? {
        guard width > 0, height > 0, rgb.count >= width * height * 3 else { return nil }
        let longEdge = max(width, height)
        if longEdge <= maxEdge {
            return rgb24ToImage(rgb, width: width, height: height)
        }
        let scale = Double(maxEdge) / Double(longEdge)
        let pw = max(1, Int((Double(width) * scale).rounded()))
        let ph = max(1, Int((Double(height) * scale).rounded()))
        var rgba = [UInt8](repeating: 255, count: pw * ph * 4)
        for y in 0..<ph {
            let sy = min(height - 1, (y * height) / ph)
            let srcRow = sy * width * 3
            let dstRow = y * pw * 4
            for x in 0..<pw {
                let sx = min(width - 1, (x * width) / pw)
                let si = srcRow + sx * 3
                let di = dstRow + x * 4
                rgba[di + 0] = rgb[si + 0]
                rgba[di + 1] = rgb[si + 1]
                rgba[di + 2] = rgb[si + 2]
            }
        }
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                data: &rgba,
                width: pw,
                height: ph,
                bitsPerComponent: 8,
                bytesPerRow: pw * 4,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
              ),
              let cg = ctx.makeImage() else { return nil }
        return UIImage(cgImage: cg)
    }

    nonisolated static func rgb24ToImage(_ rgb: [UInt8], width: Int, height: Int) -> UIImage? {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            rgba[i * 4 + 0] = rgb[i * 3 + 0]
            rgba[i * 4 + 1] = rgb[i * 3 + 1]
            rgba[i * 4 + 2] = rgb[i * 3 + 2]
        }
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                data: &rgba,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
              ),
              let cg = ctx.makeImage() else { return nil }
        return UIImage(cgImage: cg)
    }
}
