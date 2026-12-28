import Foundation
import AVFoundation
import CoreVideo
import CoreImage
#if os(iOS)
import UIKit
#endif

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
            throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_no_track")])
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

    /// Estimate total frame count from duration & nominal FPS.
    static func estimateFrameCount(durationSec: Double, fps: Float) -> Int {
        max(1, Int((durationSec * Double(max(1.0, fps))).rounded()))
    }

    /// Mux original audio track onto the newly encoded video MP4 (if source has audio).
    static func muxAudio(from sourceURL: URL, into videoOnlyURL: URL) async throws -> URL {
        let srcAsset = AVURLAsset(url: sourceURL)
        let audioTracks = try await srcAsset.loadTracks(withMediaType: .audio)
        guard let srcAudio = audioTracks.first else {
            return videoOnlyURL
        }

        let vidAsset = AVURLAsset(url: videoOnlyURL)
        let videoTracks = try await vidAsset.loadTracks(withMediaType: .video)
        guard let vidTrack = videoTracks.first else {
            return videoOnlyURL
        }

        let comp = AVMutableComposition()
        let vidDuration = try await vidAsset.load(.duration)
        let audioDuration = try await srcAsset.load(.duration)
        let commonDuration = CMTimeMinimum(vidDuration, audioDuration)

        guard let compVideo = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            return videoOnlyURL
        }
        try compVideo.insertTimeRange(CMTimeRange(start: .zero, duration: vidDuration), of: vidTrack, at: .zero)

        if let compAudio = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) {
            try compAudio.insertTimeRange(CMTimeRange(start: .zero, duration: commonDuration), of: srcAudio, at: .zero)
        }

        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("framesharp_\(UUID().uuidString).mp4")
        guard let exporter = AVAssetExportSession(asset: comp, presetName: AVAssetExportPresetPassthrough) else {
            return videoOnlyURL
        }
        exporter.outputURL = outURL
        exporter.outputFileType = .mp4
        await exporter.export()
        if exporter.status == .completed {
            try? FileManager.default.removeItem(at: videoOnlyURL)
            return outURL
        }
        return videoOnlyURL
    }

    /// Copy the original audio track verbatim (passthrough) into the output writer.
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

/// Sequential frame reader that decodes video frames one-by-one into right-side-up RGB24
/// resized to `(targetWidth, targetHeight)` without buffering the entire video in RAM.
final class VideoFrameReader {
    private let reader: AVAssetReader
    private let output: AVAssetReaderTrackOutput
    private let preferredTransform: CGAffineTransform
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private let targetWidth: Int
    private let targetHeight: Int
    private(set) var isFinished = false

    init(url: URL, targetWidth: Int, targetHeight: Int) async throws {
        self.targetWidth = targetWidth
        self.targetHeight = targetHeight
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let track = tracks.first else {
            throw NSError(domain: "FrameSharp", code: -1, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_no_track")])
        }
        self.preferredTransform = try await track.load(.preferredTransform)
        self.reader = try AVAssetReader(asset: asset)
        let settings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ]
        self.output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        self.output.alwaysCopiesSampleData = false
        guard self.reader.canAdd(self.output) else {
            throw NSError(domain: "FrameSharp", code: -2, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_read_frames")])
        }
        self.reader.add(self.output)
        guard self.reader.startReading() else {
            throw self.reader.error ?? NSError(domain: "FrameSharp", code: -3, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_decode_start")])
        }
    }

    func nextFrameRGB24() -> [UInt8]? {
        if isFinished { return nil }
        guard let sample = output.copyNextSampleBuffer(),
              let pixelBuffer = CMSampleBufferGetImageBuffer(sample) else {
            isFinished = true
            return nil
        }
        return autoreleasepool {
            var ci = CIImage(cvPixelBuffer: pixelBuffer).transformed(by: preferredTransform)
            let extent = ci.extent
            if extent.origin.x != 0 || extent.origin.y != 0 {
                ci = ci.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
            }
            let sx = CGFloat(targetWidth) / max(1, ci.extent.width)
            let sy = CGFloat(targetHeight) / max(1, ci.extent.height)
            ci = ci.transformed(by: CGAffineTransform(scaleX: sx, y: sy))

            var rgba = [UInt8](repeating: 255, count: targetWidth * targetHeight * 4)
            ciContext.render(
                ci,
                toBitmap: &rgba,
                rowBytes: targetWidth * 4,
                bounds: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight),
                format: .RGBA8,
                colorSpace: colorSpace
            )
            var rgb = [UInt8](repeating: 0, count: targetWidth * targetHeight * 3)
            let count = targetWidth * targetHeight
            for i in 0..<count {
                rgb[i * 3 + 0] = rgba[i * 4 + 0]
                rgb[i * 3 + 1] = rgba[i * 4 + 1]
                rgb[i * 3 + 2] = rgba[i * 4 + 2]
            }
            return rgb
        }
    }

    func cancel() {
        reader.cancelReading()
    }
}

/// Sequential MP4 writer converting right-side-up RGB24 frames into an H.264 MP4 file.
final class VideoFrameWriter {
    let outputURL: URL
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let width: Int
    private let height: Int
    private let fps: Double
    private var frameIndex: Int64 = 0

    init(width: Int, height: Int, fps: Double) throws {
        self.width = width
        self.height = height
        self.fps = max(1.0, fps)
        self.outputURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("framesharp_vid_\(UUID().uuidString).mp4")
        try? FileManager.default.removeItem(at: outputURL)

        self.writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
        ]
        self.input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        self.input.expectsMediaDataInRealTime = false

        let bufferAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
        ]
        self.adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: bufferAttrs
        )
        guard writer.canAdd(input) else {
            throw NSError(domain: "FrameSharp", code: -4, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_create_output")])
        }
        writer.add(input)
        guard writer.startWriting() else {
            throw writer.error ?? NSError(domain: "FrameSharp", code: -5, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_encode_start")])
        }
        writer.startSession(atSourceTime: .zero)
    }

    func appendRGB24(_ rgb: [UInt8]) throws {
        while !input.isReadyForMoreMediaData {
            Thread.sleep(forTimeInterval: 0.005)
        }
        guard let pool = adaptor.pixelBufferPool else {
            throw NSError(domain: "FrameSharp", code: -6, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_buffer_pool")])
        }
        var pbOpt: CVPixelBuffer?
        let cvStatus = CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOpt)
        guard cvStatus == kCVReturnSuccess, let pb = pbOpt else {
            throw NSError(domain: "FrameSharp", code: -7, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_alloc_frame")])
        }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }

        if let base = CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self) {
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            for y in 0..<height {
                let rowDst = base.advanced(by: y * bpr)
                let srcRow = y * width * 3
                for x in 0..<width {
                    let si = srcRow + x * 3
                    let di = x * 4
                    rowDst[di + 0] = 255
                    rowDst[di + 1] = rgb[si + 0]
                    rowDst[di + 2] = rgb[si + 1]
                    rowDst[di + 3] = rgb[si + 2]
                }
            }
        }
        let pts = CMTimeMakeWithSeconds(Double(frameIndex) / fps, preferredTimescale: 600)
        guard adaptor.append(pb, withPresentationTime: pts) else {
            throw writer.error ?? NSError(domain: "FrameSharp", code: -8, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_write_frame")])
        }
        frameIndex += 1
    }

    func finish() async throws {
        input.markAsFinished()
        await writer.finishWriting()
        if writer.status == .failed {
            throw writer.error ?? NSError(domain: "FrameSharp", code: -9, userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.video_export_failed")])
        }
    }
}
