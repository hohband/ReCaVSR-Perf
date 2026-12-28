import Foundation
import UIKit
import os

@MainActor
final class InferenceSession: ObservableObject {
    nonisolated private static let logger = Logger(subsystem: "com.example.recavsr", category: "inference")
    @Published var isRunning = false
    @Published var progress: SRJobProgress?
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
            throw NSError(domain: "FrameSharp", code: -2, userInfo: [NSLocalizedDescriptionKey: "离线资源不完整，请前往设置重新导入"])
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
            throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: "无法读取画面，请换一张图片或视频重试"])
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

        progress = SRJobProgress(
            stage: "正在准备画面…",
            currentStep: 0,
            totalSteps: tileCount * 32,
            fraction: 0.02,
            elapsedSeconds: 0,
            estimatedRemainingSeconds: nil
        )

        defer {
            isRunning = false
            activeContext = nil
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
                        init(session: InferenceSession?, start: Date, tileTotal: Int) {
                            self.session = session
                            self.start = start
                            self.tileTotal = tileTotal
                        }
                    }
                    let box = ProgressBox(session: self, start: startTime, tileTotal: tileCount)
                    let boxPtr = Unmanaged.passRetained(box).toOpaque()
                    defer { Unmanaged<ProgressBox>.fromOpaque(boxPtr).release() }

                    let cb: RecaVSRProgressCallback = { userData, step, total, stageC, frac in
                        guard let userData else { return }
                        let b = Unmanaged<ProgressBox>.fromOpaque(userData).takeUnretainedValue()
                        let overallFrac = Double(frac)
                        let elapsed = Date().timeIntervalSince(b.start)
                        let eta = (overallFrac > 0.05) ? elapsed * (1.0 - overallFrac) / overallFrac : nil
                        let s = Int(step), tot = Int(total)
                        let stageText: String
                        if overallFrac < 0.12 {
                            stageText = "正在解析画面…"
                        } else if overallFrac < 0.88 {
                            stageText = "正在重塑细节…"
                        } else {
                            stageText = "正在合成高清画面…"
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
                        }
                        // Thermal-aware brief yield under serious/critical iOS thermal pressure
                        let therm = ProcessInfo.processInfo.thermalState
                        if therm == .serious || therm == .critical {
                            Thread.sleep(forTimeInterval: 0.02)
                        }
                    }

                    // Layer-major multi-tile batch execution (streams each DiT layer ONCE across all tiles).
                    let tileBytes = tileW * tileH * 3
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
            throw NSError(domain: "FrameSharp", code: -5, userInfo: [NSLocalizedDescriptionKey: "已取消"])
        }
        guard result.0 == 0, !result.1.isEmpty else {
            Self.logger.error("image inference failed code=\(result.0, privacy: .public) tile=\(tileW, privacy: .public)x\(tileH, privacy: .public) count=\(tileCount, privacy: .public)")
            if result.0 == RECAVSR_ERR_OOM.rawValue && tileSize > 384 {
                let nextTile = (tileSize > 512) ? 512 : 384
                Self.logger.warning("image OOM -> retrying with tile=\(nextTile, privacy: .public)")
                progress = SRJobProgress(
                    stage: "正在优化内存并继续…",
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
            throw NSError(domain: "FrameSharp", code: Int(result.0), userInfo: [NSLocalizedDescriptionKey: "处理失败，请重试"])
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
                throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: "画面输出失败，请重试"])
            }
            return (bImg, aImg, result.3, tileCount, result.2)
        }

        guard let bImg = Self.rgb24ToImage(scaledRGB, width: plan.outW, height: plan.outH),
              let aImg = Self.rgb24ToImage(result.1, width: result.2.w, height: result.2.h) else {
            throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: "画面输出失败，请重试"])
        }
        return (bImg, aImg, result.3, tileCount, result.2)
        #else
        throw NSError(domain: "ReCaVSR", code: -6, userInfo: [NSLocalizedDescriptionKey: "当前构建未启用 RECAVSR_WITH_METAL_C_API"])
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
            throw NSError(domain: "FrameSharp", code: -2, userInfo: [NSLocalizedDescriptionKey: "离线资源不完整，请前往设置重新导入"])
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

            Self.logger.info("video attempt=\(attempt, privacy: .public) size=\(encW, privacy: .public)x\(encH, privacy: .public) tile=\(tileW, privacy: .public)x\(tileH, privacy: .public) count=\(tileCount, privacy: .public) kv=\(effectiveKV, privacy: .public) availMiB=\(self.availableMemoryBytes() / (1024 * 1024), privacy: .public)")

            progress = SRJobProgress(
                stage: attempt == 0 ? "正在准备视频…" : "正在优化内存并继续…",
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
                                    stage: "正在增强视频 \(shownFrame)/\(tot) 帧…",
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
                                    do {
                                        try writer.appendRGB24(cropped)
                                    } catch {
                                        Self.logger.error("VideoFrameWriter append failed: \(error.localizedDescription, privacy: .public)")
                                        return -101
                                    }
                                }
                            } else {
                                // Spatial tiling per video block with deterministic coordinate-bound seed & GPU feather blend
                                let paddedFrames = validFrames.map {
                                    Self.reflectPadRGB24($0, width: encW, height: encH, padW: plan.padW, padH: plan.padH)
                                }
                                var tileOutputs = [[UInt8]](repeating: [], count: tileCount)
                                for (ti, spec) in plan.tiles.enumerated() {
                                    box.tileIdx = ti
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
                                }

                                // Blend each valid frame across all spatial tiles on GPU and write immediately
                                let outFrameBytes = encW * encH * 3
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
                                    do {
                                        try writer.appendRGB24(blended)
                                    } catch {
                                        Self.logger.error("VideoFrameWriter append failed: \(error.localizedDescription, privacy: .public)")
                                        return -101
                                    }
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
                throw NSError(domain: "FrameSharp", code: -5, userInfo: [NSLocalizedDescriptionKey: "已取消"])
            }

            if result.0 == 0 && result.3 > 0 {
                progress = SRJobProgress(
                    stage: "正在封装视频…",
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
                    throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: "画面输出失败，请重试"])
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
        throw NSError(domain: "FrameSharp", code: Int(lastCode), userInfo: [NSLocalizedDescriptionKey: "视频处理失败，请重试"])
        #else
        throw NSError(domain: "FrameSharp", code: -6, userInfo: [NSLocalizedDescriptionKey: "当前构建未启用处理引擎"])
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
            throw NSError(domain: "FrameSharp", code: -2, userInfo: [NSLocalizedDescriptionKey: "离线资源不完整，请前往设置重新导入"])
        }

        let pw = ImageTilePipeline.alignUp(targetWidth)
        let ph = ImageTilePipeline.alignUp(targetHeight)
        guard let inputRGB = Self.imageToRGB24(inputImage, width: pw, height: ph),
              let beforeImg = Self.rgb24ToImage(inputRGB, width: pw, height: ph) else {
            throw NSError(domain: "ReCaVSR", code: -1, userInfo: [NSLocalizedDescriptionKey: "图像像素转换失败"])
        }

        cancelled = false
        isRunning = true
        lastError = nil
        lastStatus = nil
        let startTime = Date()
        let resident = UInt32(memoryTier.defaultResidentLayers)

        progress = SRJobProgress(
            stage: "正在加载 ReCaVSR 45 层模型…",
            currentStep: 0,
            totalSteps: 32,
            fraction: 0.02,
            elapsedSeconds: 0,
            estimatedRemainingSeconds: nil
        )

        defer {
            isRunning = false
            activeContext = nil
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
            throw NSError(domain: "ReCaVSR", code: -5, userInfo: [NSLocalizedDescriptionKey: "已取消推理"])
        }
        guard result.0 == 0, let afterImg = Self.rgb24ToImage(result.1, width: pw, height: ph) else {
            throw NSError(domain: "ReCaVSR", code: Int(result.0), userInfo: [NSLocalizedDescriptionKey: "Metal 推理失败（code \(result.0)）"])
        }
        return (beforeImg, afterImg, result.2)
        #else
        throw NSError(domain: "ReCaVSR", code: -6, userInfo: [NSLocalizedDescriptionKey: "当前构建未启用 RECAVSR_WITH_METAL_C_API"])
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

    static func rgb24ToImage(_ rgb: [UInt8], width: Int, height: Int) -> UIImage? {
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
