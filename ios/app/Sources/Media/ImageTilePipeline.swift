import Foundation
import CoreGraphics

/// Mobile port of benchmarks/scripts/sr_image_tiled.py tile geometry & feather blending.
/// Keeps peak activation memory bounded on 8 GB / 12 GB iPhones by running 512–768 px tiles
/// and decoding only frame 0 from the 21-frame repeated prefix.
struct ImageTileSpec: Equatable, Identifiable {
    let id = UUID()
    let row: Int
    let col: Int
    let originX: Int
    let originY: Int
    let width: Int
    let height: Int
    let blendLeft: Bool
    let blendRight: Bool
    let blendTop: Bool
    let blendBottom: Bool

    var size: Int { max(width, height) }
}

enum ImageTilePipeline {
    static func alignUp(_ value: Int, stride: Int = SRConstants.spatialTokenStride) -> Int {
        let rem = value % stride
        return rem == 0 ? value : value + (stride - rem)
    }

    /// 32-aligned overlapping tile starts covering [0, paddedLength] exactly.
    static func tileStarts(
        paddedLength: Int,
        tile: Int,
        minOverlap: Int = SRConstants.defaultMinOverlap
    ) -> [Int] {
        precondition(tile % SRConstants.spatialTokenStride == 0)
        precondition(paddedLength % SRConstants.spatialTokenStride == 0)

        if paddedLength <= tile {
            return [0]
        }

        let maxStep = max(SRConstants.spatialTokenStride, tile - minOverlap)
        let n = max(
            Int(ceil(Double(paddedLength) / Double(tile))),
            Int(ceil(Double(paddedLength - tile) / Double(maxStep))) + 1
        )
        let span = paddedLength - tile
        var starts: [Int] = [0]
        if n > 2 {
            for k in 1..<(n - 1) {
                let raw = (Double(k) * Double(span) / Double(n - 1)) / Double(SRConstants.spatialTokenStride)
                let snapped = Int(raw.rounded()) * SRConstants.spatialTokenStride
                starts.append(min(max(snapped, starts.last! + SRConstants.spatialTokenStride), span - SRConstants.spatialTokenStride))
            }
        }
        starts.append(span)
        return starts
    }

    /// Build the full tile grid for a scaled image size.
    static func buildPlan(
        inputWidth: Int,
        inputHeight: Int,
        scale: SRScale,
        tileSize: Int,
        minOverlap: Int = SRConstants.defaultMinOverlap
    ) -> (outW: Int, outH: Int, padW: Int, padH: Int, tiles: [ImageTileSpec]) {
        let outW = max(1, Int((Double(inputWidth) * scale.rawValue).rounded()))
        let outH = max(1, Int((Double(inputHeight) * scale.rawValue).rounded()))
        let padW = alignUp(outW)
        let padH = alignUp(outH)
        let tileW = min(tileSize, padW)
        let tileH = min(tileSize, padH)

        let xs = tileStarts(paddedLength: padW, tile: tileW, minOverlap: minOverlap)
        let ys = tileStarts(paddedLength: padH, tile: tileH, minOverlap: minOverlap)

        var tiles: [ImageTileSpec] = []
        for (r, y) in ys.enumerated() {
            for (c, x) in xs.enumerated() {
                tiles.append(
                    ImageTileSpec(
                        row: r,
                        col: c,
                        originX: x,
                        originY: y,
                        width: tileW,
                        height: tileH,
                        blendLeft: c > 0,
                        blendRight: c + 1 < xs.count,
                        blendTop: r > 0,
                        blendBottom: r + 1 < ys.count
                    )
                )
            }
        }
        return (outW, outH, padW, padH, tiles)
    }

    /// CPU reference feather blender (mirrors Metal feather_accumulate_rgb in recavsr_ops.metal).
    static func blendTilesCPU(
        tiles: [(spec: ImageTileSpec, rgb: [UInt8])],
        padW: Int,
        padH: Int,
        outW: Int,
        outH: Int,
        feather: Int = SRConstants.defaultFeather
    ) -> [UInt8] {
        var canvas = [Float](repeating: 0, count: padW * padH * 3)
        var weights = [Float](repeating: 0, count: padW * padH)
        let f = Float(max(1, feather))

        for (spec, rgb) in tiles {
            let tw = spec.width
            let th = spec.height
            for y in 0..<th {
                for x in 0..<tw {
                    var w: Float = 1.0
                    if spec.blendLeft && x < feather { w = min(w, (Float(x) + 0.5) / f) }
                    if spec.blendRight && x + feather >= tw { w = min(w, (Float(tw - 1 - x) + 0.5) / f) }
                    if spec.blendTop && y < feather { w = min(w, (Float(y) + 0.5) / f) }
                    if spec.blendBottom && y + feather >= th { w = min(w, (Float(th - 1 - y) + 0.5) / f) }

                    let srcIdx = (y * tw + x) * 3
                    let dstPx = (spec.originY + y) * padW + (spec.originX + x)
                    let dstIdx = dstPx * 3
                    canvas[dstIdx + 0] += Float(rgb[srcIdx + 0]) * w
                    canvas[dstIdx + 1] += Float(rgb[srcIdx + 1]) * w
                    canvas[dstIdx + 2] += Float(rgb[srcIdx + 2]) * w
                    weights[dstPx] += w
                }
            }
        }

        var output = [UInt8](repeating: 0, count: outW * outH * 3)
        for y in 0..<outH {
            for x in 0..<outW {
                let srcPx = y * padW + x
                let inv = weights[srcPx] > 0 ? (1.0 / weights[srcPx]) : 0.0
                let srcIdx = srcPx * 3
                let dstIdx = (y * outW + x) * 3
                output[dstIdx + 0] = UInt8(max(0, min(255, (canvas[srcIdx + 0] * inv).rounded())))
                output[dstIdx + 1] = UInt8(max(0, min(255, (canvas[srcIdx + 1] * inv).rounded())))
                output[dstIdx + 2] = UInt8(max(0, min(255, (canvas[srcIdx + 2] * inv).rounded())))
            }
        }
        return output
    }
}

/// Row-band streaming feather blender that accumulates overlapping RGB24 tiles in
/// row-major order (monotonically non-decreasing `originY`) and flushes finalized rows
/// directly to a raw RGB24 file on disk.
///
/// Peak RAM is O(padW * tileH * 16) (~47 MiB for 6048x8064 @ 512px tile, ~94 MiB for
/// 12096x16128 @ 512px tile) instead of O(padW * padH * 16 + tileCount * tileBytes).
final class StreamingImageTileBlender {
    let padW: Int
    let padH: Int
    let outW: Int
    let outH: Int
    let bandH: Int
    let feather: Int
    let rawRGBURL: URL

    private var canvas: [Float]
    private var weights: [Float]
    private var rowBuffer: [UInt8]
    private var fileHandle: FileHandle?
    private var flushedY: Int = 0
    private var lastOriginY: Int = 0
    private var finalized = false

    init(
        padW: Int,
        padH: Int,
        outW: Int,
        outH: Int,
        tileH: Int,
        feather: Int = SRConstants.defaultFeather
    ) throws {
        self.padW = padW
        self.padH = padH
        self.outW = outW
        self.outH = outH
        self.bandH = max(1, min(padH, tileH))
        self.feather = max(1, feather)
        self.canvas = [Float](repeating: 0, count: self.bandH * padW * 3)
        self.weights = [Float](repeating: 0, count: self.bandH * padW)
        self.rowBuffer = [UInt8](repeating: 0, count: outW * 3)

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("framesharp_blend_\(UUID().uuidString).rgb")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        self.rawRGBURL = url
        self.fileHandle = try FileHandle(forWritingTo: url)
    }

    deinit {
        try? fileHandle?.close()
    }

    func accumulate(tileRGB: UnsafePointer<UInt8>, spec: ImageTileSpec) throws {
        precondition(!finalized, "StreamingImageTileBlender already finalized")
        precondition(spec.originY >= lastOriginY, "Tiles must be accumulated in non-decreasing originY order")
        precondition(spec.height <= bandH, "Tile height exceeds band height")
        lastOriginY = spec.originY

        // Any row above spec.originY will never be touched by this or subsequent tiles.
        try flushRows(upTo: min(spec.originY, outH))

        let tw = spec.width
        let th = spec.height
        let f = Float(feather)

        var wx = [Float](repeating: 1.0, count: tw)
        if spec.blendLeft {
            let lim = min(feather, tw)
            for x in 0..<lim {
                wx[x] = min(wx[x], (Float(x) + 0.5) / f)
            }
        }
        if spec.blendRight {
            let start = max(0, tw - feather)
            for x in start..<tw {
                wx[x] = min(wx[x], (Float(tw - 1 - x) + 0.5) / f)
            }
        }

        let ox = spec.originX
        let oy = spec.originY
        let localPadW = padW
        let localBandH = bandH
        let localOutH = outH

        canvas.withUnsafeMutableBufferPointer { cBuf in
            weights.withUnsafeMutableBufferPointer { wBuf in
                wx.withUnsafeBufferPointer { wxBuf in
                    guard let cPtr = cBuf.baseAddress,
                          let wPtr = wBuf.baseAddress,
                          let wxPtr = wxBuf.baseAddress else { return }
                    for y in 0..<th {
                        let globalY = oy + y
                        if globalY >= localOutH { break }
                        var wy: Float = 1.0
                        if spec.blendTop && y < feather {
                            wy = min(wy, (Float(y) + 0.5) / f)
                        }
                        if spec.blendBottom && y + feather >= th {
                            wy = min(wy, (Float(th - 1 - y) + 0.5) / f)
                        }
                        let slot = globalY % localBandH
                        let dstRowPx = slot * localPadW + ox
                        let srcRow = y * tw * 3
                        let maxX = min(tw, localPadW - ox)
                        for x in 0..<maxX {
                            let w = min(wy, wxPtr[x])
                            let sIdx = srcRow + x * 3
                            let dPx = dstRowPx + x
                            let dIdx = dPx * 3
                            cPtr[dIdx + 0] += Float(tileRGB[sIdx + 0]) * w
                            cPtr[dIdx + 1] += Float(tileRGB[sIdx + 1]) * w
                            cPtr[dIdx + 2] += Float(tileRGB[sIdx + 2]) * w
                            wPtr[dPx] += w
                        }
                    }
                }
            }
        }
    }

    func finish() throws -> URL {
        if !finalized {
            try flushRows(upTo: outH)
            try fileHandle?.close()
            fileHandle = nil
            canvas.removeAll(keepingCapacity: false)
            weights.removeAll(keepingCapacity: false)
            rowBuffer.removeAll(keepingCapacity: false)
            finalized = true
        }
        return rawRGBURL
    }

    func abortAndCleanup() {
        try? fileHandle?.close()
        fileHandle = nil
        canvas.removeAll(keepingCapacity: false)
        weights.removeAll(keepingCapacity: false)
        rowBuffer.removeAll(keepingCapacity: false)
        finalized = true
        try? FileManager.default.removeItem(at: rawRGBURL)
    }

    private func flushRows(upTo targetY: Int) throws {
        guard targetY > flushedY, let fh = fileHandle else { return }
        let localPadW = padW
        let localOutW = outW
        let localBandH = bandH
        let rowByteCount = localOutW * 3

        for y in flushedY..<targetY {
            let slot = y % localBandH
            let slotPxBase = slot * localPadW
            let slotCBase = slotPxBase * 3

            canvas.withUnsafeMutableBufferPointer { cBuf in
                weights.withUnsafeMutableBufferPointer { wBuf in
                    rowBuffer.withUnsafeMutableBufferPointer { rBuf in
                        guard let cPtr = cBuf.baseAddress,
                              let wPtr = wBuf.baseAddress,
                              let rPtr = rBuf.baseAddress else { return }
                        for x in 0..<localOutW {
                            let w = wPtr[slotPxBase + x]
                            let inv = w > 0 ? (1.0 / w) : 0.0
                            let cIdx = slotCBase + x * 3
                            let rIdx = x * 3
                            let rVal = (cPtr[cIdx + 0] * inv).rounded()
                            let gVal = (cPtr[cIdx + 1] * inv).rounded()
                            let bVal = (cPtr[cIdx + 2] * inv).rounded()
                            rPtr[rIdx + 0] = UInt8(max(0, min(255, Int(rVal))))
                            rPtr[rIdx + 1] = UInt8(max(0, min(255, Int(gVal))))
                            rPtr[rIdx + 2] = UInt8(max(0, min(255, Int(bVal))))
                        }
                        // Zero out the ring slot so future rows reusing this slot start clean.
                        memset(wPtr.advanced(by: slotPxBase), 0, localPadW * MemoryLayout<Float>.stride)
                        memset(cPtr.advanced(by: slotCBase), 0, localPadW * 3 * MemoryLayout<Float>.stride)
                    }
                }
            }

            let rowData = rowBuffer.withUnsafeBytes { Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: $0.baseAddress!), count: rowByteCount, deallocator: .none) }
            try fh.write(contentsOf: rowData)
        }
        flushedY = targetY
    }
}
