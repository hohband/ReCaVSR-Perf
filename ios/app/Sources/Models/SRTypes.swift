import Foundation
import CoreGraphics

enum SRMediaKind: String, Codable, CaseIterable {
    case image
    case video
}

enum SRScale: Double, CaseIterable, Identifiable {
    case x2 = 2.0
    case x4 = 4.0

    var id: Double { rawValue }
    var label: String { "\(Int(rawValue))×" }
}

enum SRColorFix: String, CaseIterable, Identifiable {
    case none
    case wavelet
    case adain

    var id: String { rawValue }
    var label: String {
        switch self {
        case .none: return "无"
        case .wavelet: return "柔和 (Wavelet)"
        case .adain: return "色彩对齐 (AdaIN)"
        }
    }
}

enum SRMemoryTier: String, Codable {
    case lowMem8GB     // 0-1 resident layer, tile 512
    case balanced12GB  // up to 12 resident layers, tile 768
    case desktopMac    // 30 resident layers, tile 1152

    var displayName: String {
        switch self {
        case .lowMem8GB: return "低内存流式 (6–8 GB)"
        case .balanced12GB: return "均衡模式 (12 GB)"
        case .desktopMac: return "桌面高性能"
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
    var scale: SRScale = .x4
    var colorFix: SRColorFix = .none
    var tileSize: Int = 768
    var seed: UInt32 = 42
    var previewOnly: Bool = false // Single tile for image, first 21 frames for video
}

struct SRJobProgress: Equatable {
    var stage: String
    var currentStep: Int
    var totalSteps: Int
    var fraction: Double
    var elapsedSeconds: Double
    var estimatedRemainingSeconds: Double?
}

struct SRConstants {
    static let prefixRGBFrames = 21
    static let bodyRGBFrames = 8
    static let spatialTokenStride = 32
    static let defaultMinOverlap = 128
    static let defaultFeather = 96

    /// Default recommended Hybrid W4-Asym-G64 (FFN) + W8A16-G128 (Attn/LQ) package (3.73 GiB)
    /// produced by ios/tools/pack_v2_hybrid_from_v1.py; engine also stays compatible with v1 (4.96 GiB).
    static let expectedPackageName = "recavsr_ios_v2_hybrid.bin"
    static let legacyV1PackageName = "recavsr_ios_v1.bin"
    static let expectedManifestName = "manifest.json"
    static let expectedPackageBytes: Int64 = 4_007_477_248
    static let expectedPackageSHA256 = "26e2ac1319dfa98ebda05b12bdcd62be9365434d9d82a34305dee2d1cc5804f2"
    static let legacyV1PackageSHA256 = "dda19005b5f8651902780e301cfefa36332f23027088720fd7d9a6427348f048"
    static let supportedPackageSHA256s: Set<String> = [expectedPackageSHA256, legacyV1PackageSHA256]
}
