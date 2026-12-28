import SwiftUI
import PhotosUI
import AVKit
import UniformTypeIdentifiers

@main
struct ReCaVSRApp: App {
    @StateObject private var modelManager = ModelManager()
    @StateObject private var session = InferenceSession()
    @StateObject private var languageManager = LanguageManager.shared
    @StateObject private var storeManager = StoreManager()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(modelManager)
                .environmentObject(session)
                .environmentObject(languageManager)
                .environmentObject(storeManager)
                .environment(\.locale, languageManager.locale)
                .environment(\.layoutDirection, languageManager.layoutDirection)
                .preferredColorScheme(.dark)
                #if os(macOS)
                .frame(minWidth: 720, minHeight: 560)
                #endif
        }
        #if os(macOS)
        .defaultSize(width: 980, height: 760)
        #endif
    }
}

private enum DarkroomPalette {
    static let bg = Color(red: 0.04, green: 0.04, blue: 0.05)
    static let surface = Color(red: 0.09, green: 0.09, blue: 0.10)
    static let surfaceElevated = Color(red: 0.13, green: 0.13, blue: 0.15)
    static let hairline = Color.white.opacity(0.09)
    static let accent = Color(red: 1.0, green: 0.62, blue: 0.04) // Cinema Signal Amber
    static let accentInk = Color.black
}

private enum SelectedMedia {
    case image(PlatformImage)
    case video(url: URL, thumbnail: PlatformImage?, width: Int, height: Int, duration: Double, hasAudio: Bool)
}

private struct EnhancedResult {
    let mediaKind: SRMediaKind
    let beforeImage: PlatformImage
    let afterImage: PlatformImage
    let originalSizeText: String
    let enhancedSizeText: String
    let scaleLabel: String
    let elapsedSeconds: Double
    let imageURL: URL?
    let videoURL: URL?
    let frameCount: Int?
}

struct ContentView: View {
    @EnvironmentObject private var modelManager: ModelManager
    @EnvironmentObject private var session: InferenceSession
    @EnvironmentObject private var languageManager: LanguageManager
    @EnvironmentObject private var storeManager: StoreManager

    @State private var pickerItem: PhotosPickerItem?
    @State private var selectedMedia: SelectedMedia?
    @State private var result: EnhancedResult?

    @State private var config = SRTaskConfig()
    @State private var showSettings = false
    @State private var showPaywall = false
    @State private var showFileImporter = false
    @State private var isProcessing = false
    @State private var processingText: String?

    @State private var toastMessage: String?
    @State private var saveError: String?

    var body: some View {
        NavigationStack {
            ZStack {
                DarkroomPalette.bg.ignoresSafeArea()

                VStack(spacing: 12) {
                    headerBar

                    // Single unified preview window for images & videos, original & enhanced, and live processing
                    UnifiedPreviewStage(
                        content: unifiedPreviewContent,
                        isProcessing: isProcessing,
                        livePreview: session.livePreview,
                        progress: session.progress,
                        processingFallbackText: processingText,
                        pickerItem: $pickerItem,
                        onImportFiles: { showFileImporter = true },
                        onClearMedia: {
                            selectedMedia = nil
                            result = nil
                            pickerItem = nil
                            toastMessage = nil
                        },
                        onCancelProcessing: { session.cancel() }
                    )
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    if selectedMedia != nil || result != nil {
                        opticalReadoutStrip
                    }

                    if let res = result, !isProcessing {
                        resultActionDeck(res)
                            .transition(.move(edge: .bottom).combined(with: .opacity))
                    } else if !isProcessing {
                        controlsCard
                        primaryActionButton
                    }

                    if let toastMessage {
                        Label(toastMessage, systemImage: "checkmark.circle.fill")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(DarkroomPalette.accent)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 14)
            }
            .animation(.easeOut(duration: 0.22), value: result != nil)
            .animation(.easeOut(duration: 0.20), value: isProcessing)
            .hideNavigationBarIfSupported()
            .sheet(isPresented: $showSettings) {
                SettingsSheet(colorFix: $config.colorFix)
            }
            .sheet(isPresented: $showPaywall) {
                PaywallSheet()
            }
            .fileImporter(
                isPresented: $showFileImporter,
                allowedContentTypes: [.image, .movie]
            ) { imported in
                if case .success(let url) = imported {
                    Task { await loadFromFileURL(url) }
                }
            }
            .onChange(of: pickerItem) { _, newItem in
                guard let newItem else { return }
                Task { await loadFromPhotosPicker(newItem) }
            }
            .alert(L10n.tr("common.alert.title"), isPresented: Binding(
                get: { saveError != nil },
                set: { if !$0 { saveError = nil } }
            )) {
                Button(L10n.tr("common.ok"), role: .cancel) {}
            } message: {
                Text(saveError ?? "")
            }
            .task {
                if ProcessInfo.processInfo.arguments.contains("-RECAVSR_E2E_TEST") {
                    await runAutomatedE2ETest()
                }
            }
        }
    }

    private var isModelReady: Bool {
        if case .ready = modelManager.state { return true }
        return false
    }

    private var unifiedPreviewContent: UnifiedPreviewContent {
        guard let media = selectedMedia else {
            return .empty
        }
        switch media {
        case .image(let img):
            if let res = result, res.mediaKind == .image {
                return .image(before: res.beforeImage, after: res.afterImage, scaleLabel: res.scaleLabel)
            }
            return .image(before: img, after: nil, scaleLabel: nil)

        case .video(let url, let thumb, let w, let h, let dur, let hasAudio):
            if let res = result, res.mediaKind == .video, let outURL = res.videoURL {
                return .video(
                    beforeURL: url,
                    beforeThumbnail: res.beforeImage,
                    afterURL: outURL,
                    afterThumbnail: res.afterImage,
                    contentSize: CGSize(width: w, height: h),
                    duration: dur,
                    hasAudio: hasAudio,
                    scaleLabel: res.scaleLabel
                )
            }
            return .video(
                beforeURL: url,
                beforeThumbnail: thumb,
                afterURL: nil,
                afterThumbnail: nil,
                contentSize: CGSize(width: w, height: h),
                duration: dur,
                hasAudio: hasAudio,
                scaleLabel: nil
            )
        }
    }

    // MARK: - Header Bar

    private var headerBar: some View {
        HStack {
            if result != nil && !isProcessing {
                Button {
                    result = nil
                    toastMessage = nil
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "chevron.backward")
                            .font(.system(size: 14, weight: .semibold))
                        Text(L10n.tr("common.back"))
                            .font(.subheadline.weight(.medium))
                    }
                    .foregroundStyle(.white)
                    .padding(.vertical, 6)
                }
            } else {
                let appName = L10n.tr("app.name")
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(appName)
                        .font(.system(size: 24, weight: .bold))
                        .foregroundStyle(.white)
                    if appName.caseInsensitiveCompare("FrameSharp") != .orderedSame {
                        Text("FRAMESHARP")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .tracking(1.8)
                            .foregroundStyle(DarkroomPalette.accent)
                    }
                }
            }

            Spacer()

            if result != nil && !isProcessing {
                Text(L10n.tr("home.compare.title"))
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.white.opacity(0.88))
                Spacer()
            }

            if !storeManager.isProUnlocked && result == nil {
                Button {
                    showPaywall = true
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "sparkles")
                            .font(.system(size: 11, weight: .bold))
                        Text("PRO")
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                    }
                    .foregroundStyle(DarkroomPalette.accentInk)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(DarkroomPalette.accent, in: Capsule())
                }
                .disabled(isProcessing)
                .opacity(isProcessing ? 0.45 : 1.0)
            }

            Button {
                showSettings = true
            } label: {
                ZStack(alignment: .topTrailing) {
                    Image(systemName: "slider.horizontal.3")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(.white.opacity(0.9))
                        .frame(width: 36, height: 36)
                        .background(DarkroomPalette.surfaceElevated, in: Circle())
                        .overlay(Circle().stroke(DarkroomPalette.hairline, lineWidth: 0.75))
                    if !isModelReady {
                        Circle()
                            .fill(DarkroomPalette.accent)
                            .frame(width: 8, height: 8)
                            .offset(x: -1, y: 1)
                    }
                }
            }
            .disabled(isProcessing)
            .opacity(isProcessing ? 0.45 : 1.0)
        }
        .padding(.top, 4)
        .padding(.bottom, 2)
    }

    // MARK: - Optical Readout Strip

    private var opticalReadoutStrip: some View {
        HStack(spacing: 8) {
            if let res = result, !isProcessing {
                metricBadge("\(res.originalSizeText) → \(res.enhancedSizeText)")
                if let fc = res.frameCount {
                    metricBadge(L10n.tr("home.badge.frames", fc))
                }
                metricBadge(String(format: "%.1fs", res.elapsedSeconds), highlighted: true)
            } else if let media = selectedMedia {
                switch media {
                case .image(let img):
                    let w = img.pixelWidth
                    let h = img.pixelHeight
                    let tw = w * Int(config.scale.rawValue)
                    let th = h * Int(config.scale.rawValue)
                    metricBadge("\(w)×\(h)")
                    Image(systemName: "arrow.right")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(DarkroomPalette.accent)
                    metricBadge("\(tw)×\(th)", highlighted: true)
                case .video(_, _, let w, let h, let dur, let hasAudio):
                    let tw = w * Int(config.scale.rawValue)
                    let th = h * Int(config.scale.rawValue)
                    metricBadge("\(w)×\(h) → \(tw)×\(th)")
                    metricBadge(String(format: "%.1fs", dur))
                    if hasAudio {
                        metricBadge(L10n.tr("home.badge.audio"))
                    }
                }
            }
            Spacer()
        }
        .environment(\.layoutDirection, .leftToRight)
    }

    // MARK: - Controls & Result Action Decks

    private var controlsCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(L10n.tr("home.controls.scale"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.6))
                Spacer()
                if !isModelReady {
                    Button {
                        showSettings = true
                    } label: {
                        Text(L10n.tr("home.controls.import_offline"))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(DarkroomPalette.accent)
                    }
                }
            }

            // Analog lens magnification dial
            HStack(spacing: 8) {
                ForEach(SRScale.allCases) { s in
                    let active = (config.scale == s)
                    let locked = !storeManager.canUse(scale: s)
                    Button {
                        withAnimation(.spring(response: 0.22, dampingFraction: 0.8)) {
                            config.scale = s
                        }
                    } label: {
                        VStack(spacing: 2) {
                            HStack(spacing: 4) {
                                Text(s.label)
                                    .font(.system(size: 17, weight: .bold, design: .monospaced))
                                if locked {
                                    Image(systemName: "lock.fill")
                                        .font(.system(size: 11, weight: .semibold))
                                }
                            }
                            Text(locked ? "PRO" : s.subtitle)
                                .font(.system(size: 11, weight: locked ? .semibold : .medium))
                                .opacity(active ? 0.85 : 0.55)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .background(
                            active ? DarkroomPalette.accent : DarkroomPalette.surfaceElevated,
                            in: RoundedRectangle(cornerRadius: 11, style: .continuous)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 11, style: .continuous)
                                .stroke(active ? Color.clear : Color.white.opacity(0.08), lineWidth: 0.6)
                        )
                        .foregroundStyle(active ? DarkroomPalette.accentInk : .white)
                    }
                }
            }

            // Color style strip
            HStack(spacing: 8) {
                Text(L10n.tr("home.controls.color_style"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.6))
                Spacer()
                HStack(spacing: 4) {
                    ForEach(SRColorFix.allCases) { c in
                        let active = (config.colorFix == c)
                        Button {
                            config.colorFix = c
                        } label: {
                            Text(c.label)
                                .font(.system(size: 12, weight: .medium))
                                .padding(.horizontal, 11)
                                .padding(.vertical, 6)
                                .background(
                                    active ? Color.white.opacity(0.16) : Color.clear,
                                    in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                                )
                                .foregroundStyle(active ? .white : .white.opacity(0.5))
                        }
                    }
                }
                .padding(3)
                .background(Color.black.opacity(0.35), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
            }
        }
        .padding(14)
        .background(DarkroomPalette.surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(DarkroomPalette.hairline, lineWidth: 0.75)
        )
    }

    private var primaryActionButton: some View {
        let needsPro = !storeManager.canUse(scale: config.scale)
        let isDisabled = isProcessing || (!needsPro && selectedMedia == nil)
        return Button {
            if needsPro {
                showPaywall = true
            } else {
                Task { await runEnhance() }
            }
        } label: {
            HStack(spacing: 6) {
                if needsPro {
                    Image(systemName: "lock.open.fill")
                        .font(.system(size: 14, weight: .semibold))
                    Text(L10n.tr("iap.action.unlock_scale", config.scale.label, storeManager.displayPrice))
                } else {
                    Text(selectedMedia == nil ? L10n.tr("home.action.select_first") : L10n.tr("home.action.enhance", config.scale.label))
                }
            }
            .font(.system(size: 16, weight: .semibold))
            .frame(maxWidth: .infinity)
            .padding(.vertical, 15)
            .background(
                isDisabled ? DarkroomPalette.surfaceElevated : DarkroomPalette.accent,
                in: RoundedRectangle(cornerRadius: 14, style: .continuous)
            )
            .foregroundStyle(isDisabled ? .white.opacity(0.35) : DarkroomPalette.accentInk)
        }
        .disabled(isDisabled)
    }

    private func resultActionDeck(_ res: EnhancedResult) -> some View {
        HStack(spacing: 10) {
            Button {
                Task { await saveResultToPhotos(res) }
            } label: {
                Label(L10n.tr("common.save"), systemImage: "square.and.arrow.down")
                    .font(.subheadline.weight(.semibold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
                    .background(DarkroomPalette.accent, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .foregroundStyle(DarkroomPalette.accentInk)
            }

            if let videoURL = res.videoURL {
                ShareLink(item: videoURL) {
                    Label(L10n.tr("common.share"), systemImage: "square.and.arrow.up")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(DarkroomPalette.surfaceElevated, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .stroke(Color.white.opacity(0.12), lineWidth: 0.75)
                        )
                        .foregroundStyle(.white)
                }
            } else if let imageURL = res.imageURL {
                ShareLink(
                    item: imageURL,
                    preview: SharePreview(L10n.tr("app.name"), image: Image(platformImage: res.afterImage))
                ) {
                    Label(L10n.tr("common.share"), systemImage: "square.and.arrow.up")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(DarkroomPalette.surfaceElevated, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .stroke(Color.white.opacity(0.12), lineWidth: 0.75)
                        )
                        .foregroundStyle(.white)
                }
            } else {
                ShareLink(
                    item: Image(platformImage: res.afterImage),
                    preview: SharePreview(L10n.tr("app.name"), image: Image(platformImage: res.afterImage))
                ) {
                    Label(L10n.tr("common.share"), systemImage: "square.and.arrow.up")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(DarkroomPalette.surfaceElevated, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .stroke(Color.white.opacity(0.12), lineWidth: 0.75)
                        )
                        .foregroundStyle(.white)
                }
            }
        }
    }

    private func metricBadge(_ text: String, highlighted: Bool = false) -> some View {
        Text(text)
            .font(.system(size: 11, weight: .medium, design: .monospaced))
            .foregroundStyle(highlighted ? DarkroomPalette.accent : .white.opacity(0.72))
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(DarkroomPalette.surfaceElevated, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .stroke(highlighted ? DarkroomPalette.accent.opacity(0.35) : Color.white.opacity(0.08), lineWidth: 0.6)
            )
    }

    // MARK: - Actions

    private func loadFromPhotosPicker(_ item: PhotosPickerItem) async {
        toastMessage = nil
        result = nil
        if let data = try? await item.loadTransferable(type: Data.self),
           let image = PlatformImage.make(data: data) {
            selectedMedia = .image(image)
            return
        }
        if let movie = try? await item.loadTransferable(type: VideoTransferable.self) {
            await loadVideoMetadata(url: movie.url)
        }
    }

    private func loadFromFileURL(_ url: URL) async {
        toastMessage = nil
        result = nil
        let accessing = url.startAccessingSecurityScopedResource()
        defer { if accessing { url.stopAccessingSecurityScopedResource() } }

        let ext = url.pathExtension.lowercased()
        if ["mp4", "mov", "m4v"].contains(ext) {
            let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(url.lastPathComponent)
            try? FileManager.default.removeItem(at: tmp)
            if (try? FileManager.default.copyItem(at: url, to: tmp)) != nil {
                await loadVideoMetadata(url: tmp)
            }
        } else if let data = try? Data(contentsOf: url), let img = PlatformImage.make(data: data) {
            selectedMedia = .image(img)
        }
    }

    private func loadVideoMetadata(url: URL) async {
        do {
            let meta = try await VideoStreamPipeline.probeMetadata(url: url)
            let thumb = await MediaEnhancer.generateVideoThumbnail(url: url)
            selectedMedia = .video(
                url: url,
                thumbnail: thumb,
                width: meta.width,
                height: meta.height,
                duration: meta.durationSec,
                hasAudio: meta.hasAudio
            )
        } catch {
            saveError = L10n.tr("home.error.read_video")
        }
    }

    private func runEnhance() async {
        guard storeManager.canUse(scale: config.scale) else {
            showPaywall = true
            return
        }
        guard let media = selectedMedia else { return }
        toastMessage = nil
        result = nil

        guard let pkgURL = modelManager.packageURL else {
            saveError = L10n.tr("home.error.import_model_first")
            return
        }

        switch media {
        case .video(let url, _, let w, let h, _, _):
            let origSizeText = "\(w)×\(h)"
            isProcessing = true
            processingText = L10n.tr("processing.preparing_video")
            do {
                let out = try await session.runVideoSuperResolution(
                    packageURL: pkgURL,
                    inputURL: url,
                    scale: config.scale,
                    seed: config.seed
                )
                isProcessing = false
                result = EnhancedResult(
                    mediaKind: .video,
                    beforeImage: out.beforeFrame,
                    afterImage: out.afterFrame,
                    originalSizeText: origSizeText,
                    enhancedSizeText: "\(out.outSize.w)×\(out.outSize.h)",
                    scaleLabel: config.scale.label,
                    elapsedSeconds: out.elapsed,
                    imageURL: nil,
                    videoURL: out.outputVideoURL,
                    frameCount: out.frameCount
                )
            } catch {
                isProcessing = false
                saveError = error.localizedDescription
            }

        case .image(let inputImage):
            let origSizeText = "\(inputImage.pixelWidth)×\(inputImage.pixelHeight)"
            let tileSize = session.selectMaxSafeTileSize()
            isProcessing = true
            processingText = L10n.tr("processing.preparing_image")

            do {
                let out = try await session.runTiledSuperResolution(
                    packageURL: pkgURL,
                    inputImage: inputImage,
                    scale: config.scale,
                    tileSize: tileSize,
                    minOverlap: SRConstants.defaultMinOverlap,
                    feather: SRConstants.defaultFeather,
                    previewSingleTile: false,
                    seed: config.seed
                )
                isProcessing = false
                result = EnhancedResult(
                    mediaKind: .image,
                    beforeImage: out.before,
                    afterImage: out.after,
                    originalSizeText: origSizeText,
                    enhancedSizeText: "\(out.outSize.w)×\(out.outSize.h)",
                    scaleLabel: config.scale.label,
                    elapsedSeconds: out.elapsed,
                    imageURL: out.outputImageURL,
                    videoURL: nil,
                    frameCount: nil
                )
            } catch {
                isProcessing = false
                saveError = error.localizedDescription
            }
        }
    }

    private func saveResultToPhotos(_ res: EnhancedResult) async {
        do {
            if let videoURL = res.videoURL {
                try await MediaEnhancer.saveVideoToPhotos(videoURL)
            } else if let imageURL = res.imageURL {
                try await MediaEnhancer.saveImageFileToPhotos(imageURL)
            } else {
                try await MediaEnhancer.saveImageToPhotos(res.afterImage)
            }
            toastMessage = L10n.tr("home.toast.saved")
        } catch {
            saveError = error.localizedDescription
        }
    }

    private func runAutomatedE2ETest() async {
        print("[E2E] Starting automated E2E test on device")
        // Wait briefly for ModelManager to finish checking offline package
        for _ in 0..<20 {
            if isModelReady { break }
            try? await Task.sleep(nanoseconds: 250_000_000)
        }
        guard isModelReady else {
            print("[E2E] FAIL: Model not ready")
            return
        }
        guard let imgURL = Bundle.main.url(forResource: "demo_b0_lr", withExtension: "png"),
              let data = try? Data(contentsOf: imgURL),
              let demoImg = PlatformImage.make(data: data) else {
            print("[E2E] FAIL: demo_b0_lr.png not found in bundle")
            return
        }
        selectedMedia = .image(demoImg)
        config.scale = .x1
        print("[E2E] Loaded demo image \(Int(demoImg.size.width))x\(Int(demoImg.size.height)), starting 1x tiled enhance...")
        try? await Task.sleep(nanoseconds: 400_000_000)
        await runEnhance()
        if let res = result {
            print("[E2E] PASS: Enhanced \(res.originalSizeText) -> \(res.enhancedSizeText) in \(String(format: "%.2f", res.elapsedSeconds))s")
        } else {
            print("[E2E] FAIL: result is nil, saveError=\(saveError ?? "none")")
        }
    }
}

private struct VideoTransferable: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            let dst = FileManager.default.temporaryDirectory
                .appendingPathComponent("import_\(UUID().uuidString).\(received.file.pathExtension)")
            try FileManager.default.copyItem(at: received.file, to: dst)
            return Self(url: dst)
        }
    }
}
