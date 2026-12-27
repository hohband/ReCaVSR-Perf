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

        let binURL = dir.appendingPathComponent(SRConstants.expectedPackageName)
        guard fm.fileExists(atPath: binURL.path),
              let attrs = try? fm.attributesOfItem(atPath: binURL.path),
              let size = attrs[.size] as? Int64 else {
            state = .missing
            packageURL = nil
            return
        }

        packageURL = binURL
        state = .ready(bytes: size)
    }

    func availableDiskBytes() -> Int64 {
        let url = modelsDirectory
        if let vals = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let cap = vals.volumeAvailableCapacityForImportantUsage {
            return cap
        }
        return 0
    }

    /// Import a user-provided recavsr_ios_v1.bin from Files app / AirDrop / Finder.
    func importLocalFile(from sourceURL: URL) async {
        let accessing = sourceURL.startAccessingSecurityScopedResource()
        defer { if accessing { sourceURL.stopAccessingSecurityScopedResource() } }

        let dstURL = modelsDirectory.appendingPathComponent(SRConstants.expectedPackageName)
        do {
            try fm.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
            if fm.fileExists(atPath: dstURL.path) {
                try fm.removeItem(at: dstURL)
            }
            try fm.copyItem(at: sourceURL, to: dstURL)
            await verifyPackage(at: dstURL)
        } catch {
            state = .failed(message: "导入失败：\(error.localizedDescription)")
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

            if hash == SRConstants.expectedPackageSHA256 {
                let attrs = try fm.attributesOfItem(atPath: url.path)
                let size = (attrs[.size] as? Int64) ?? SRConstants.expectedPackageBytes
                packageURL = url
                state = .ready(bytes: size)
            } else {
                state = .failed(message: "SHA-256 校验失败（\(hash.prefix(12))…）")
            }
        } catch {
            state = .failed(message: "校验异常：\(error.localizedDescription)")
        }
    }

    func deletePackage() {
        let binURL = modelsDirectory.appendingPathComponent(SRConstants.expectedPackageName)
        try? fm.removeItem(at: binURL)
        packageURL = nil
        state = .missing
    }
}
