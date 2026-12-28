import Foundation
import UIKit
import AVFoundation
import CoreImage
import CoreImage.CIFilterBuiltins
import Photos

/// Handles loading user photos/videos, generating preview super-resolution outputs
/// with CoreImage (for immediate interactive before/after inspection), and saving to Photos.
enum MediaEnhancer {
    private static let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    static func upscaleImage(
        _ input: UIImage,
        scale: SRScale,
        colorFix: SRColorFix
    ) -> UIImage? {
        guard let ciIn = CIImage(image: input) else { return nil }

        // Cap extreme output edge on simulator/mobile to stay responsive and memory-safe
        let factor = CGFloat(scale.rawValue)
        let maxEdge: CGFloat = 4096.0
        let targetW = ciIn.extent.width * factor
        let targetH = ciIn.extent.height * factor
        let clampedFactor: CGFloat
        if max(targetW, targetH) > maxEdge {
            clampedFactor = maxEdge / max(ciIn.extent.width, ciIn.extent.height)
        } else {
            clampedFactor = factor
        }

        let lanczos = CIFilter.lanczosScaleTransform()
        lanczos.inputImage = ciIn
        lanczos.scale = Float(clampedFactor)
        lanczos.aspectRatio = 1.0
        guard var current = lanczos.outputImage else { return nil }

        // Mild detail enhancement for crisp SR preview
        let sharpen = CIFilter.sharpenLuminance()
        sharpen.inputImage = current
        sharpen.sharpness = (scale == .x4) ? 0.55 : 0.35
        if let out = sharpen.outputImage {
            current = out
        }

        if colorFix != .none {
            let vibrance = CIFilter.vibrance()
            vibrance.inputImage = current
            vibrance.amount = (colorFix == .adain) ? 0.12 : 0.06
            if let out = vibrance.outputImage {
                current = out
            }
        }

        let extent = current.extent.integral
        guard let cg = ciContext.createCGImage(current, from: extent) else { return nil }
        return UIImage(cgImage: cg, scale: 1.0, orientation: input.imageOrientation)
    }

    static func generateVideoThumbnail(url: URL) async -> UIImage? {
        let asset = AVURLAsset(url: url)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        let time = CMTime(seconds: 0.0, preferredTimescale: 600)
        return await withCheckedContinuation { cont in
            generator.generateCGImageAsynchronously(for: time) { cgImage, _, _ in
                if let cgImage {
                    cont.resume(returning: UIImage(cgImage: cgImage))
                } else {
                    cont.resume(returning: nil)
                }
            }
        }
    }

    static func saveImageToPhotos(_ image: UIImage) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw NSError(
                domain: "ReCaVSR",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.photo_permission_image")]
            )
        }
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetChangeRequest.creationRequestForAsset(from: image)
        }
    }

    static func saveVideoToPhotos(_ url: URL) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw NSError(
                domain: "FrameSharp",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.photo_permission_video")]
            )
        }
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
        }
    }
}
