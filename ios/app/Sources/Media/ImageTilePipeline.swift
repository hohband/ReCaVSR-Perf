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
