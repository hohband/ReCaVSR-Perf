import Foundation
import CryptoKit

@MainActor
final class ModelManager: ObservableObject {
    enum State: Equatable {
        case missing
        case downloading(progress: Double)
        case verifying
        case ready(bytes: Int64)
        case failed(message: String)
    }

    @Published var state: State = .missing
    @Published var packageURL: URL?
    @Published var isBundled: Bool = false

    private let fm = FileManager.default

    var modelsDirectory: URL {
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
        return docs.appendingPathComponent("Models", isDirectory: true)
    }

    init() {
        checkLocalPackage()
    }

    func checkLocalPackage() {
        let dir = modelsDirectory
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        var mutableDir = dir
        try? mutableDir.setResourceValues(rv)

        let packageNames = [
            SRConstants.expectedPackageName,
            SRConstants.legacyV2PackageName,
            SRConstants.legacyV1PackageName,
        ]
        // 1. Prefer user-imported model in Documents/Models/ if present.
        for name in packageNames {
            let binURL = dir.appendingPathComponent(name)
            if fm.fileExists(atPath: binURL.path),
               let attrs = try? fm.attributesOfItem(atPath: binURL.path),
               let size = attrs[.size] as? Int64 {
                packageURL = binURL
                isBundled = false
                state = .ready(bytes: size)
                return
            }
        }
        // 2. Fall back to model bundled inside the app package (read-only mmap, zero copy).
        var searchDirs: [URL] = []
        if let resURL = Bundle.main.resourceURL {
            searchDirs.append(resURL)
        }
        searchDirs.append(Bundle.main.bundleURL)
        if let envDir = ProcessInfo.processInfo.environment["RECAVSR_MODEL_DIR"], !envDir.isEmpty {
            searchDirs.append(URL(fileURLWithPath: envDir, isDirectory: true))
        }
        for searchDir in searchDirs {
            for name in packageNames {
                let binURL = searchDir.appendingPathComponent(name)
                let manURL = searchDir.appendingPathComponent(SRConstants.expectedManifestName)
                if fm.fileExists(atPath: binURL.path),
                   fm.fileExists(atPath: manURL.path),
                   let attrs = try? fm.attributesOfItem(atPath: binURL.path),
                   let size = attrs[.size] as? Int64 {
                    packageURL = binURL
                    isBundled = true
                    state = .ready(bytes: size)
                    return
                }
            }
        }
        state = .missing
        packageURL = nil
        isBundled = false
    }

    func availableDiskBytes() -> Int64 {
        let url = modelsDirectory
        if let vals = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let cap = vals.volumeAvailableCapacityForImportantUsage {
            return cap
        }
        return 0
    }

    /// Import a user-provided recavsr_ios_v3_sub3g.bin (or legacy v2_hybrid / v1) from Files app / AirDrop / Finder.
    func importLocalFile(from sourceURL: URL) async {
        let accessing = sourceURL.startAccessingSecurityScopedResource()
        defer { if accessing { sourceURL.stopAccessingSecurityScopedResource() } }

        let targetName: String
        switch sourceURL.lastPathComponent {
        case SRConstants.legacyV2PackageName:
            targetName = SRConstants.legacyV2PackageName
        case SRConstants.legacyV1PackageName:
            targetName = SRConstants.legacyV1PackageName
        default:
            targetName = SRConstants.expectedPackageName
        }
        let dstURL = modelsDirectory.appendingPathComponent(targetName)
        do {
            try fm.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
            if fm.fileExists(atPath: dstURL.path) {
                try fm.removeItem(at: dstURL)
            }
            try fm.copyItem(at: sourceURL, to: dstURL)
            await verifyPackage(at: dstURL)
        } catch {
            state = .failed(message: L10n.tr("error.import_failed"))
        }
    }

    /// Stream SHA-256 verification without loading the 4.96 GiB file into RAM.
    func verifyPackage(at url: URL) async {
        state = .verifying
        do {
            let hash = try await Task.detached(priority: .utility) { () -> String in
                let handle = try FileHandle(forReadingFrom: url)
                defer { try? handle.close() }
                var hasher = SHA256()
                let chunkSize = 8 * 1024 * 1024
                while autoreleasepool(invoking: {
                    guard let data = try? handle.read(upToCount: chunkSize), !data.isEmpty else {
                        return false
                    }
                    hasher.update(data: data)
                    return true
                }) {}
                return hasher.finalize().map { String(format: "%02x", $0) }.joined()
            }.value

            if SRConstants.supportedPackageSHA256s.contains(hash) {
                let attrs = try fm.attributesOfItem(atPath: url.path)
                let size = (attrs[.size] as? Int64) ?? SRConstants.expectedPackageBytes
                packageURL = url
                isBundled = false
                state = .ready(bytes: size)
            } else {
                state = .failed(message: L10n.tr("error.invalid_package"))
            }
        } catch {
            state = .failed(message: L10n.tr("error.verify_failed"))
        }
    }

    func deletePackage() {
        for name in [
            SRConstants.expectedPackageName,
            SRConstants.legacyV2PackageName,
            SRConstants.legacyV1PackageName,
        ] {
            let binURL = modelsDirectory.appendingPathComponent(name)
            try? fm.removeItem(at: binURL)
        }
        checkLocalPackage()
    }
}
