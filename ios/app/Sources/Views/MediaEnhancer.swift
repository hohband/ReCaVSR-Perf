import Foundation
#if os(iOS)
import UIKit
import Photos
#elseif os(macOS)
import AppKit
import UniformTypeIdentifiers
#endif
import AVFoundation
import CoreImage
import CoreImage.CIFilterBuiltins

/// Handles loading user photos/videos, generating preview super-resolution outputs
/// with CoreImage (for immediate interactive before/after inspection), and saving to Photos / disk.
enum MediaEnhancer {
    private static let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    static func upscaleImage(
        _ input: PlatformImage,
        scale: SRScale,
        colorFix: SRColorFix
    ) -> PlatformImage? {
        guard let ciIn = CIImage(platformImage: input) else { return nil }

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
        #if os(iOS)
        return UIImage(cgImage: cg, scale: 1.0, orientation: input.imageOrientation)
        #else
        return NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
        #endif
    }

    static func generateVideoThumbnail(url: URL) async -> PlatformImage? {
        let asset = AVURLAsset(url: url)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        let time = CMTime(seconds: 0.0, preferredTimescale: 600)
        return await withCheckedContinuation { cont in
            generator.generateCGImageAsynchronously(for: time) { cgImage, _, _ in
                if let cgImage {
                    cont.resume(returning: PlatformImage.make(cgImage: cgImage))
                } else {
                    cont.resume(returning: nil)
                }
            }
        }
    }

    static func saveImageToPhotos(_ image: PlatformImage) async throws {
        #if os(iOS)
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
        #elseif os(macOS)
        guard let tiff = image.tiffRepresentation,
              let bitmap = NSBitmapImageRep(data: tiff),
              let png = bitmap.representation(using: .png, properties: [:]) else {
            throw NSError(
                domain: "FrameSharp",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Failed to encode PNG image."]
            )
        }
        await MainActor.run {
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.png]
            panel.nameFieldStringValue = "FrameSharp_Enhanced.png"
            if panel.runModal() == .OK, let destURL = panel.url {
                try? png.write(to: destURL)
            }
        }
        #endif
    }

    static func saveImageFileToPhotos(_ url: URL) async throws {
        #if os(iOS)
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw NSError(
                domain: "ReCaVSR",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: L10n.tr("error.photo_permission_image")]
            )
        }
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetChangeRequest.creationRequestForAssetFromImage(atFileURL: url)
        }
        #elseif os(macOS)
        await MainActor.run {
            let panel = NSSavePanel()
            if let ut = UTType(filenameExtension: url.pathExtension) {
                panel.allowedContentTypes = [ut]
            }
            panel.nameFieldStringValue = url.lastPathComponent
            if panel.runModal() == .OK, let destURL = panel.url {
                try? FileManager.default.removeItem(at: destURL)
                try? FileManager.default.copyItem(at: url, to: destURL)
            }
        }
        #endif
    }

    static func saveVideoToPhotos(_ url: URL) async throws {
        #if os(iOS)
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
        #elseif os(macOS)
        await MainActor.run {
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.mpeg4Movie, .quickTimeMovie]
            panel.nameFieldStringValue = url.lastPathComponent
            if panel.runModal() == .OK, let destURL = panel.url {
                try? FileManager.default.removeItem(at: destURL)
                try? FileManager.default.copyItem(at: url, to: destURL)
            }
        }
        #endif
    }
}
