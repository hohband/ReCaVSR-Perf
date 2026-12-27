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
            throw NSError(domain: "ReCaVSR", code: -2, userInfo: [NSLocalizedDescriptionKey: "未找到 manifest.json"])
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
            throw NSError(domain: "ReCaVSR", code: -1, userInfo: [NSLocalizedDescriptionKey: "图像预缩放失败"])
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

        progress = SRJobProgress(
            stage: "正在加载模型（共 \(tileCount) 个分片）…",
            currentStep: 0,
            totalSteps: tileCount * 32,
            fraction: 0.01,
            elapsedSeconds: 0,
            estimatedRemainingSeconds: nil
        )

        defer {
            isRunning = false
            activeContext = nil
        }

        #if RECAVSR_WITH_METAL_C_API
        let result = await Task.detached(priority: .userInitiated) { [weak self] () -> (Int32, [(spec: ImageTileSpec, rgb: [UInt8])], Double) in
            var outputs: [(spec: ImageTileSpec, rgb: [UInt8])] = []
            outputs.reserveCapacity(tileCount)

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
                        let stageStr = stageC.map { String(cString: $0) } ?? "DiT"
                        let overallFrac = Double(frac)
                        let elapsed = Date().timeIntervalSince(b.start)
                        let eta = (overallFrac > 0.05) ? elapsed * (1.0 - overallFrac) / overallFrac : nil
                        let tTot = b.tileTotal
                        let s = Int(step), tot = Int(total)
                        Task { @MainActor in
                            b.session?.progress = SRJobProgress(
                                stage: "批处理 \(tTot) 分片 · \(stageStr) \(s)/\(tot)",
                                currentStep: s,
                                totalSteps: tot,
                                fraction: overallFrac,
                                elapsedSeconds: elapsed,
                                estimatedRemainingSeconds: eta
                            )
                        }
                    }

                    // Phase 2: Layer-major multi-tile batch execution (streams each DiT layer ONCE across all tiles).
                    let tileBytes = tileSize * tileSize * 3
                    var inTiles: [[UInt8]] = activeTiles.map { spec in
                        Self.cropTileRGB24(
                            paddedRGB,
                            fullW: plan.padW,
                            originX: spec.originX,
                            originY: spec.originY,
                            tile: spec.size
                        )
                    }
                    var outFlat = [UInt8](repeating: 0, count: tileCount * tileBytes)
                    _ = recavsr_reset_stream(handle, UInt32(tileSize), UInt32(tileSize), seed)

                    // Flatten inputs for stable pointer array
                    var inFlat = [UInt8]()
                    inFlat.reserveCapacity(tileCount * tileBytes)
                    for t in inTiles { inFlat.append(contentsOf: t) }
                    inTiles.removeAll()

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
                                        UInt32(tileSize),
                                        UInt32(tileSize),
                                        outArr.baseAddress,
                                        cb,
                                        boxPtr
                                    )
                                }
                            }
                        }
                    }
                    if rSt != RECAVSR_OK { return rSt.rawValue }
                    for (ti, spec) in activeTiles.enumerated() {
                        let start = ti * tileBytes
                        outputs.append((spec: spec, rgb: Array(outFlat[start..<(start + tileBytes)])))
                    }
                    return RECAVSR_OK.rawValue
                }
            }
            return (status, outputs, Date().timeIntervalSince(startTime))
        }.value

        if result.0 == RECAVSR_ERR_CANCELLED.rawValue {
            throw NSError(domain: "ReCaVSR", code: -5, userInfo: [NSLocalizedDescriptionKey: "已取消推理"])
        }
        guard result.0 == 0, !result.1.isEmpty else {
            throw NSError(domain: "ReCaVSR", code: Int(result.0), userInfo: [NSLocalizedDescriptionKey: "Metal 分片推理失败（code \(result.0)）"])
        }

        // Preview single tile directly vs feather-blend full grid.
        if previewSingleTile, let first = result.1.first {
            let beforeTile = Self.cropTileRGB24(
                paddedRGB,
                fullW: plan.padW,
                originX: first.spec.originX,
                originY: first.spec.originY,
                tile: first.spec.size
            )
            guard let bImg = Self.rgb24ToImage(beforeTile, width: first.spec.size, height: first.spec.size),
                  let aImg = Self.rgb24ToImage(first.rgb, width: first.spec.size, height: first.spec.size) else {
                throw NSError(domain: "ReCaVSR", code: -1, userInfo: [NSLocalizedDescriptionKey: "分片图像转换失败"])
            }
            return (bImg, aImg, result.2, tileCount, (first.spec.size, first.spec.size))
        }

        let blended = ImageTilePipeline.blendTilesCPU(
            tiles: result.1,
            padW: plan.padW,
            padH: plan.padH,
            outW: plan.outW,
            outH: plan.outH,
            feather: feather
        )
        guard let bImg = Self.rgb24ToImage(scaledRGB, width: plan.outW, height: plan.outH),
              let aImg = Self.rgb24ToImage(blended, width: plan.outW, height: plan.outH) else {
            throw NSError(domain: "ReCaVSR", code: -1, userInfo: [NSLocalizedDescriptionKey: "拼接图像转换失败"])
        }
        return (bImg, aImg, result.2, tileCount, (plan.outW, plan.outH))
        #else
        throw NSError(domain: "ReCaVSR", code: -6, userInfo: [NSLocalizedDescriptionKey: "当前构建未启用 RECAVSR_WITH_METAL_C_API"])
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

    nonisolated static func cropTileRGB24(_ src: [UInt8], fullW: Int, originX: Int, originY: Int, tile: Int) -> [UInt8] {
        var dst = [UInt8](repeating: 0, count: tile * tile * 3)
        let rowBytes = tile * 3
        for y in 0..<tile {
            let srcStart = ((originY + y) * fullW + originX) * 3
            let dstStart = y * rowBytes
            dst[dstStart..<(dstStart + rowBytes)] = src[srcStart..<(srcStart + rowBytes)]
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
            throw NSError(domain: "ReCaVSR", code: -2, userInfo: [NSLocalizedDescriptionKey: "未找到 manifest.json"])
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
