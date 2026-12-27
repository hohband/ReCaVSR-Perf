import Foundation
import UIKit

@MainActor
final class InferenceSession: ObservableObject {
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

    /// Automatically detects available memory and picks the largest safe 32-aligned tile size.
    /// Uses Metal C ABI profile (os_proc_available_memory on iOS) with physical-memory fallback.
    func selectMaxSafeTileSize() -> Int {
        var availBytes: UInt64 = 0
        #if RECAVSR_WITH_METAL_C_API
        var profile = RecaVSRDeviceProfile()
        if recavsr_query_device_profile(&profile) == RECAVSR_OK {
            availBytes = max(profile.process_available_bytes, profile.recommended_max_working_set_bytes)
        }
        #endif
        if availBytes == 0 {
            availBytes = ProcessInfo.processInfo.physicalMemory
        }
        let availGiB = Double(availBytes) / (1024.0 * 1024.0 * 1024.0)
        if availGiB >= 10.0 {
            return 1152
        } else if availGiB >= 6.5 {
            return 1024
        } else if availGiB >= 4.5 {
            return 768
        } else {
            return 512
        }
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
        // Ensure H.264 even dimensions
        let encW = (outW % 2 == 0) ? outW : outW + 1
        let encH = (outH % 2 == 0) ? outH : outH + 1
        let padW = ImageTilePipeline.alignUp(encW)
        let padH = ImageTilePipeline.alignUp(encH)
        let estTotalFrames = VideoStreamPipeline.estimateFrameCount(durationSec: meta.durationSec, fps: meta.fps)

        let reader = try await VideoFrameReader(url: inputURL, targetWidth: encW, targetHeight: encH)
        let writer = try VideoFrameWriter(width: encW, height: encH, fps: Double(meta.fps))

        cancelled = false
        isRunning = true
        lastError = nil
        lastStatus = nil
        let startTime = Date()
        let resident = UInt32(memoryTier.defaultResidentLayers)

        progress = SRJobProgress(
            stage: "正在准备视频…",
            currentStep: 0,
            totalSteps: estTotalFrames,
            fraction: 0.01,
            elapsedSeconds: 0,
            estimatedRemainingSeconds: nil
        )

        defer {
            isRunning = false
            activeContext = nil
        }

        #if RECAVSR_WITH_METAL_C_API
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
                    _ = recavsr_reset_stream(handle, UInt32(padH), UInt32(padW), seed)

                    final class VideoProgressBox {
                        weak var session: InferenceSession?
                        let start: Date
                        let estTotal: Int
                        var baseFrames: Int = 0
                        var blockValid: Int = 1
                        init(session: InferenceSession?, start: Date, estTotal: Int) {
                            self.session = session
                            self.start = start
                            self.estTotal = max(1, estTotal)
                        }
                    }
                    let box = VideoProgressBox(session: self, start: startTime, estTotal: estTotalFrames)
                    let boxPtr = Unmanaged.passRetained(box).toOpaque()
                    defer { Unmanaged<VideoProgressBox>.fromOpaque(boxPtr).release() }

                    let cb: RecaVSRProgressCallback = { userData, _, _, _, blockFrac in
                        guard let userData else { return }
                        let b = Unmanaged<VideoProgressBox>.fromOpaque(userData).takeUnretainedValue()
                        let done = Double(b.baseFrames) + Double(b.blockValid) * Double(blockFrac)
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
                            Thread.sleep(forTimeInterval: 0.02)
                        }
                    }

                    let frameBytesPad = padW * padH * 3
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

                        // Build padded NHWC input buffer [blockFrames, padH, padW, 3]
                        var inBatch = [UInt8]()
                        inBatch.reserveCapacity(blockFrames * frameBytesPad)
                        for i in 0..<blockFrames {
                            let src = (i < validFrames.count) ? validFrames[i] : validFrames.last!
                            let padded = Self.reflectPadRGB24(src, width: encW, height: encH, padW: padW, padH: padH)
                            inBatch.append(contentsOf: padded)
                        }

                        let validCount = validFrames.count
                        var outBatch = [UInt8](repeating: 0, count: validCount * frameBytesPad)
                        box.baseFrames = processedFrames
                        box.blockValid = validCount

                        let bSt: RecaVSRStatus = inBatch.withUnsafeBufferPointer { inBuf in
                            outBatch.withUnsafeMutableBufferPointer { outBuf in
                                recavsr_process_video_block(
                                    handle,
                                    inBuf.baseAddress,
                                    UInt32(blockFrames),
                                    UInt32(padH),
                                    UInt32(padW),
                                    UInt32(validCount),
                                    outBuf.baseAddress,
                                    cb,
                                    boxPtr
                                )
                            }
                        }
                        if bSt != RECAVSR_OK { return bSt.rawValue }

                        for fi in 0..<validCount {
                            let start = fi * frameBytesPad
                            let cropped = Self.cropTileRGB24(
                                Array(outBatch[start..<(start + frameBytesPad)]),
                                fullW: padW,
                                fullH: padH,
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
                                return RECAVSR_ERR_INVALID_ARG.rawValue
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
            throw NSError(domain: "FrameSharp", code: -5, userInfo: [NSLocalizedDescriptionKey: "已取消"])
        }
        guard result.0 == 0, result.3 > 0 else {
            throw NSError(domain: "FrameSharp", code: Int(result.0), userInfo: [NSLocalizedDescriptionKey: "视频处理失败，请重试"])
        }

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
        #else
        throw NSError(domain: "FrameSharp", code: -6, userInfo: [NSLocalizedDescriptionKey: "当前构建未启用处理引擎"])
        #endif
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
