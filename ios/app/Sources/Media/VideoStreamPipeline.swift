import Foundation
import AVFoundation
import CoreVideo

/// Streaming video block schedule matching recavsr_infer/video.py:
///   prefix block = 21 RGB frames (6 latents)
///   body block   = 8 RGB frames (2 latents)
struct VideoBlockSpec: Equatable {
    let index: Int
    let startFrame: Int
    let validFrames: Int
    let paddedFrames: Int
}

final class VideoStreamPipeline {
    static func blockSchedule(totalFrames: Int) -> [VideoBlockSpec] {
        guard totalFrames > 0 else { return [] }
        var result: [VideoBlockSpec] = []
        var start = 0
        var idx = 0
        while start < totalFrames {
            let block = (start == 0) ? SRConstants.prefixRGBFrames : SRConstants.bodyRGBFrames
            let valid = min(block, totalFrames - start)
            result.append(VideoBlockSpec(index: idx, startFrame: start, validFrames: valid, paddedFrames: block))
            start += valid
            idx += 1
        }
        return result
    }

    /// Inspect video track metadata without decoding frames into memory.
    static func probeMetadata(url: URL) async throws -> (width: Int, height: Int, fps: Float, durationSec: Double, hasAudio: Bool) {
        let asset = AVURLAsset(url: url)
        let videoTracks = try await asset.loadTracks(withMediaType: .video)
        guard let vTrack = videoTracks.first else {
            throw NSError(domain: "ReCaVSR", code: -1, userInfo: [NSLocalizedDescriptionKey: "未找到视频轨道"])
        }
        let naturalSize = try await vTrack.load(.naturalSize)
        let transform = try await vTrack.load(.preferredTransform)
        let fps = try await vTrack.load(.nominalFrameRate)
        let duration = try await asset.load(.duration)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)

        let rect = CGRect(origin: .zero, size: naturalSize).applying(transform)
        return (
            width: Int(abs(rect.width).rounded()),
            height: Int(abs(rect.height).rounded()),
            fps: max(1.0, fps),
            durationSec: CMTimeGetSeconds(duration),
            hasAudio: !audioTracks.isEmpty
        )
    }

    /// Copy the original audio track verbatim (passthrough) into the output writer.
    /// Addresses the CLI limitation where outputs contain no audio.
    static func passthroughAudio(
        from reader: AVAssetReader,
        asset: AVURLAsset,
        to writer: AVAssetWriter
    ) async throws -> (output: AVAssetReaderTrackOutput, input: AVAssetWriterInput)? {
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        guard let audioTrack = audioTracks.first else { return nil }

        let formatDescriptions = try await audioTrack.load(.formatDescriptions)
        let output = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: nil)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { return nil }
        reader.add(output)

        let input = AVAssetWriterInput(
            mediaType: .audio,
            outputSettings: nil,
            sourceFormatHint: formatDescriptions.first
        )
        input.expectsMediaDataInRealTime = false
        guard writer.canAdd(input) else { return nil }
        writer.add(input)
        return (output, input)
    }

    /// Configure hardware HEVC/H.264 writer input for streaming chunk-by-chunk output.
    static func makeVideoWriterInput(width: Int, height: Int, useHEVC: Bool = true) -> AVAssetWriterInput {
        let codec: AVVideoCodecType = useHEVC ? .hevc : .h264
        let settings: [String: Any] = [
            AVVideoCodecKey: codec,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = false
        return input
    }
}
