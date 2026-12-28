import Foundation
import CoreGraphics
import UIKit

enum SRMediaKind: String, Codable, CaseIterable {
    case image
    case video
}

enum SRScale: Double, CaseIterable, Identifiable {
    case x1 = 1.0
    case x2 = 2.0
    case x4 = 4.0

    var id: Double { rawValue }
    var label: String { "\(Int(rawValue))×" }
    var requiresPro: Bool {
        switch self {
        case .x1: return false
        case .x2, .x4: return true
        }
    }
    var subtitle: String {
        switch self {
        case .x1: return L10n.tr("scale.x1.subtitle")
        case .x2: return L10n.tr("scale.x2.subtitle")
        case .x4: return L10n.tr("scale.x4.subtitle")
        }
    }
}

enum SRColorFix: String, CaseIterable, Identifiable {
    case none
    case wavelet
    case adain

    var id: String { rawValue }
    var label: String {
        switch self {
        case .none: return L10n.tr("color.none")
        case .wavelet: return L10n.tr("color.wavelet")
        case .adain: return L10n.tr("color.adain")
        }
    }
}

enum SRMemoryTier: String, Codable {
    case lowMem8GB     // 0-1 resident layer, tile 512
    case balanced12GB  // up to 12 resident layers, tile 768
    case desktopMac    // 30 resident layers, tile 1152

    var displayName: String {
        switch self {
        case .lowMem8GB: return L10n.tr("tier.low_mem")
        case .balanced12GB: return L10n.tr("tier.balanced")
        case .desktopMac: return L10n.tr("tier.desktop")
        }
    }

    var defaultTileSize: Int {
        switch self {
        case .lowMem8GB: return 768
        case .balanced12GB: return 1024
        case .desktopMac: return 1024
        }
    }

    var defaultResidentLayers: Int {
        switch self {
        case .lowMem8GB: return 0
        case .balanced12GB: return 0
        case .desktopMac: return 30
        }
    }
}

struct SRTaskConfig: Equatable {
    var scale: SRScale = .x1
    var colorFix: SRColorFix = .none
    var seed: UInt32 = 42
}

struct SRJobProgress: Equatable {
    var stage: String
    var currentStep: Int
    var totalSteps: Int
    var fraction: Double
    var elapsedSeconds: Double
    var estimatedRemainingSeconds: Double?
}

/// Normalized [0, 1] tile geometry in output image coordinates for live preview overlays.
struct SRTileRect: Identifiable, Equatable {
    let id: Int
    let row: Int
    let col: Int
    let normalizedRect: CGRect
    let blendLeft: Bool
    let blendRight: Bool
    let blendTop: Bool
    let blendBottom: Bool
}

/// Normalized [0, 1] overlap band between adjacent tiles for the stitching animation.
struct SRSeamBand: Identifiable, Equatable {
    let id: String
    let isVertical: Bool
    let normalizedRect: CGRect
}

enum SRStitchPhase: Equatable {
    case idle
    case processingTiles
    case stitching(progress: Double)
    case completed
}

/// Real-time preview state emitted by InferenceSession during image or video processing.
struct SRLivePreview {
    let mediaKind: SRMediaKind
    var baseImage: UIImage?
    var progressiveImage: UIImage?
    var contentSize: CGSize
    var tiles: [SRTileRect]
    var seamBands: [SRSeamBand]
    var activeTileIndices: Set<Int>
    var completedTileIndices: Set<Int>
    var stitchPhase: SRStitchPhase
    var currentFrameIndex: Int?
    var totalFrames: Int?
}

struct SRConstants {
    static let prefixRGBFrames = 21
    static let bodyRGBFrames = 8
    static let spatialTokenStride = 32
    static let defaultMinOverlap = 128
    static let defaultFeather = 96

    /// Default recommended Sub-3 GiB Hybrid package (2.996 GiB: L0/L29 W8, L1/L28 W8-Attn+W4-FFN,
    /// L2..L27 W4-Asym-G64, FlashDecoder selective W8 FFN) produced by ios/tools/pack_v3_sub3g_from_v1.py.
    /// Engine also stays fully backward compatible with v2_hybrid (3.73 GiB) and v1 (4.96 GiB).
    static let expectedPackageName = "recavsr_ios_v3_sub3g.bin"
    static let legacyV2PackageName = "recavsr_ios_v2_hybrid.bin"
    static let legacyV1PackageName = "recavsr_ios_v1.bin"
    static let expectedManifestName = "manifest.json"
    static let expectedPackageBytes: Int64 = 3_217_211_392
    static let expectedPackageSHA256 = "940791ffecbac4769fc45191822fd7d61ebc537914f5a148e8dca80684917ac2"
    static let legacyV2PackageSHA256 = "26e2ac1319dfa98ebda05b12bdcd62be9365434d9d82a34305dee2d1cc5804f2"
    static let legacyV1PackageSHA256 = "dda19005b5f8651902780e301cfefa36332f23027088720fd7d9a6427348f048"
    static let supportedPackageSHA256s: Set<String> = [
        expectedPackageSHA256,
        legacyV2PackageSHA256,
        legacyV1PackageSHA256,
    ]
}
