import Foundation
import CoreGraphics
import CoreImage
import SwiftUI

#if os(iOS)
import UIKit
typealias PlatformImage = UIImage
#elseif os(macOS)
import AppKit
typealias PlatformImage = NSImage
#endif

extension PlatformImage {
    var pixelSize: CGSize {
        #if os(iOS)
        return CGSize(width: size.width * scale, height: size.height * scale)
        #else
        if let cg = cgImage(forProposedRect: nil, context: nil, hints: nil) {
            return CGSize(width: cg.width, height: cg.height)
        }
        if let rep = representations.first, rep.pixelsWide > 0, rep.pixelsHigh > 0 {
            return CGSize(width: rep.pixelsWide, height: rep.pixelsHigh)
        }
        return size
        #endif
    }

    var pixelWidth: Int { max(1, Int(pixelSize.width.rounded())) }
    var pixelHeight: Int { max(1, Int(pixelSize.height.rounded())) }

    static func make(cgImage: CGImage) -> PlatformImage {
        #if os(iOS)
        return UIImage(cgImage: cgImage)
        #else
        return NSImage(cgImage: cgImage, size: NSSize(width: cgImage.width, height: cgImage.height))
        #endif
    }

    static func make(data: Data) -> PlatformImage? {
        #if os(iOS)
        return UIImage(data: data)
        #else
        return NSImage(data: data)
        #endif
    }

    var underlyingCGImage: CGImage? {
        #if os(iOS)
        return cgImage
        #else
        var rect = NSRect(origin: .zero, size: size)
        return cgImage(forProposedRect: &rect, context: nil, hints: nil)
        #endif
    }
}

extension Image {
    init(platformImage: PlatformImage) {
        #if os(iOS)
        self.init(uiImage: platformImage)
        #else
        self.init(nsImage: platformImage)
        #endif
    }
}

extension CIImage {
    convenience init?(platformImage: PlatformImage) {
        #if os(iOS)
        self.init(image: platformImage)
        #else
        guard let cg = platformImage.underlyingCGImage else { return nil }
        self.init(cgImage: cg)
        #endif
    }
}

extension View {
    @ViewBuilder
    func inlineNavigationBarTitleIfSupported() -> some View {
        #if os(iOS)
        self.navigationBarTitleDisplayMode(.inline)
        #else
        self
        #endif
    }

    @ViewBuilder
    func hideNavigationBarIfSupported() -> some View {
        #if os(iOS)
        self.toolbar(.hidden, for: .navigationBar)
        #else
        self
        #endif
    }
}
