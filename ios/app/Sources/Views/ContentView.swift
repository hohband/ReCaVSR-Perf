import SwiftUI
import PhotosUI
import AVKit
import UniformTypeIdentifiers

@main
struct ReCaVSRApp: App {
    @StateObject private var modelManager = ModelManager()
    @StateObject private var session = InferenceSession()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(modelManager)
                .environmentObject(session)
                .preferredColorScheme(.dark)
        }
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
    case image(UIImage)
    case video(url: URL, thumbnail: UIImage?, width: Int, height: Int, duration: Double, hasAudio: Bool)
}

private struct EnhancedResult {
    let mediaKind: SRMediaKind
    let beforeImage: UIImage
    let afterImage: UIImage
    let originalSizeText: String
    let enhancedSizeText: String
    let scaleLabel: String
    let elapsedSeconds: Double
    let videoURL: URL?
    let frameCount: Int?
}

struct ContentView: View {
    @EnvironmentObject private var modelManager: ModelManager
    @EnvironmentObject private var session: InferenceSession

    @State private var pickerItem: PhotosPickerItem?
    @State private var selectedMedia: SelectedMedia?
    @State private var result: EnhancedResult?

    @State private var config = SRTaskConfig()
    @State private var showSettings = false
    @State private var showFileImporter = false
    @State private var isProcessing = false
    @State private var processingText = "正在处理…"

    @State private var toastMessage: String?
    @State private var saveError: String?
    @State private var showVideoCompare = false
    @State private var avPlayer: AVPlayer?

    var body: some View {
        NavigationStack {
            ZStack {
                DarkroomPalette.bg.ignoresSafeArea()

                if let result {
                    resultView(result)
                        .transition(.opacity.combined(with: .scale(scale: 0.985)))
                } else {
                    homeView
                }

                if isProcessing {
                    processingOverlay
                        .transition(.opacity)
                }
            }
            .animation(.easeOut(duration: 0.22), value: result != nil)
            .animation(.easeOut(duration: 0.18), value: isProcessing)
            .toolbar(.hidden, for: .navigationBar)
            .sheet(isPresented: $showSettings) {
                SettingsSheet(colorFix: $config.colorFix)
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
            .alert("提示", isPresented: Binding(
                get: { saveError != nil },
                set: { if !$0 { saveError = nil } }
            )) {
                Button("好", role: .cancel) {}
            } message: {
                Text(saveError ?? "")
            }
        }
    }

    private var isModelReady: Bool {
        if case .ready = modelManager.state { return true }
        return false
    }

    // MARK: - Header Bar

    private var headerBar: some View {
        HStack {
            if result != nil {
                Button {
                    avPlayer?.pause()
                    avPlayer = nil
                    result = nil
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "chevron.left")
                            .font(.system(size: 14, weight: .semibold))
                        Text("返回")
                            .font(.subheadline.weight(.medium))
                    }
                    .foregroundStyle(.white)
                    .padding(.vertical, 6)
                }
            } else {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text("清帧")
                        .font(.system(size: 24, weight: .bold))
                        .foregroundStyle(.white)
                    Text("FRAMESHARP")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .tracking(1.8)
                        .foregroundStyle(DarkroomPalette.accent)
                }
            }

            Spacer()

            if result != nil {
                Text("前后对比")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.white.opacity(0.88))
                Spacer()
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
        }
        .padding(.top, 4)
        .padding(.bottom, 2)
    }

    // MARK: - Home View

    private var homeView: some View {
        VStack(spacing: 16) {
            headerBar

            mediaStageCard

            controlsCard

            primaryActionButton

            if let toastMessage {
                Label(toastMessage, systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(DarkroomPalette.accent)
            }

            Spacer(minLength: 0)
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 16)
    }

    @ViewBuilder
    private var mediaStageCard: some View {
        if let media = selectedMedia {
            VStack(spacing: 10) {
                ZStack(alignment: .topTrailing) {
                    ZStack {
                        Color.black

                        switch media {
                        case .image(let img):
                            Image(uiImage: img)
                                .resizable()
                                .scaledToFit()
                                .frame(maxWidth: .infinity)
                                .frame(height: 360)
                        case .video(_, let thumb, _, _, _, _):
                            if let thumb {
                                Image(uiImage: thumb)
                                    .resizable()
                                    .scaledToFit()
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 360)
                            }
                            Circle()
                                .fill(Color.black.opacity(0.65))
                                .frame(width: 58, height: 58)
                                .overlay(Circle().stroke(Color.white.opacity(0.75), lineWidth: 1))
                                .overlay(
                                    Image(systemName: "play.fill")
                                        .font(.system(size: 20))
                                        .foregroundStyle(.white)
                                        .offset(x: 2)
                                )
                        }

                        ViewfinderReticle()
                            .padding(10)
                            .allowsHitTesting(false)
                    }
                    .frame(height: 360)
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .stroke(DarkroomPalette.hairline, lineWidth: 0.75)
                    )

                    Button {
                        selectedMedia = nil
                        pickerItem = nil
                        toastMessage = nil
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundStyle(.white)
                            .frame(width: 28, height: 28)
                            .background(Color.black.opacity(0.72), in: Circle())
                            .overlay(Circle().stroke(Color.white.opacity(0.22), lineWidth: 0.6))
                    }
                    .padding(14)
                }

                // Minimal optical readout strip
                HStack(spacing: 10) {
                    switch media {
                    case .image(let img):
                        let w = Int(img.size.width * img.scale)
                        let h = Int(img.size.height * img.scale)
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
                            metricBadge("含音频")
                        }
                    }
                    Spacer()
                }
            }
        } else {
            ZStack {
                DarkroomPalette.surface

                // Subtle precision viewfinder grid
                GeometryReader { geo in
                    Path { p in
                        let w = geo.size.width
                        let h = geo.size.height
                        for i in 1...2 {
                            let x = w * CGFloat(i) / 3
                            let y = h * CGFloat(i) / 3
                            p.move(to: CGPoint(x: x, y: 0))
                            p.addLine(to: CGPoint(x: x, y: h))
                            p.move(to: CGPoint(x: 0, y: y))
                            p.addLine(to: CGPoint(x: w, y: y))
                        }
                    }
                    .stroke(Color.white.opacity(0.035), lineWidth: 0.5)
                }

                ViewfinderReticle()
                    .padding(16)
                    .allowsHitTesting(false)

                VStack(spacing: 22) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .fill(DarkroomPalette.surfaceElevated)
                            .frame(width: 64, height: 64)
                            .overlay(
                                RoundedRectangle(cornerRadius: 16, style: .continuous)
                                    .stroke(Color.white.opacity(0.12), lineWidth: 0.75)
                            )
                        Image(systemName: "viewfinder")
                            .font(.system(size: 28, weight: .light))
                            .foregroundStyle(DarkroomPalette.accent)
                    }

                    VStack(spacing: 6) {
                        Text("还原清晰细节")
                            .font(.system(size: 22, weight: .semibold))
                            .foregroundStyle(.white)
                        Text("导入照片或视频，一键提升至最高 4 倍清晰度")
                            .font(.footnote)
                            .foregroundStyle(.white.opacity(0.55))
                            .multilineTextAlignment(.center)
                    }

                    HStack(spacing: 10) {
                        PhotosPicker(selection: $pickerItem, matching: .any(of: [.images, .videos])) {
                            Label("相册", systemImage: "photo")
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 13)
                                .background(Color.white, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                                .foregroundStyle(.black)
                        }

                        Button {
                            showFileImporter = true
                        } label: {
                            Label("文件", systemImage: "folder")
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 13)
                                .background(DarkroomPalette.surfaceElevated, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                                        .stroke(Color.white.opacity(0.12), lineWidth: 0.75)
                                )
                                .foregroundStyle(.white)
                        }
                    }
                    .padding(.horizontal, 24)
                }
                .padding(.vertical, 44)
            }
            .frame(maxWidth: .infinity)
            .frame(height: 360)
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .stroke(DarkroomPalette.hairline, lineWidth: 0.75)
            )
        }
    }

    private var controlsCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("放大倍率")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.6))
                Spacer()
                if !isModelReady {
                    Button {
                        showSettings = true
                    } label: {
                        Text("导入离线资源")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(DarkroomPalette.accent)
                    }
                }
            }

            // Analog lens magnification dial
            HStack(spacing: 8) {
                ForEach(SRScale.allCases) { s in
                    let active = (config.scale == s)
                    Button {
                        withAnimation(.spring(response: 0.22, dampingFraction: 0.8)) {
                            config.scale = s
                        }
                    } label: {
                        VStack(spacing: 3) {
                            Text(s.label)
                                .font(.system(size: 18, weight: .bold, design: .monospaced))
                            Text(s.subtitle)
                                .font(.system(size: 11, weight: .medium))
                                .opacity(active ? 0.85 : 0.5)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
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
                Text("色彩风格")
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
            .padding(.top, 2)
        }
        .padding(14)
        .background(DarkroomPalette.surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(DarkroomPalette.hairline, lineWidth: 0.75)
        )
    }

    private var primaryActionButton: some View {
        Button {
            Task { await runEnhance() }
        } label: {
            Text(selectedMedia == nil ? "先选择照片或视频" : "开始增强  \(config.scale.label)")
                .font(.system(size: 16, weight: .semibold))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 16)
                .background(
                    selectedMedia == nil ? DarkroomPalette.surfaceElevated : DarkroomPalette.accent,
                    in: RoundedRectangle(cornerRadius: 14, style: .continuous)
                )
                .foregroundStyle(selectedMedia == nil ? .white.opacity(0.35) : DarkroomPalette.accentInk)
        }
        .disabled(selectedMedia == nil || isProcessing)
    }

    // MARK: - Result Comparison View

    private func resultView(_ res: EnhancedResult) -> some View {
        VStack(spacing: 14) {
            headerBar

            if let videoURL = res.videoURL {
                VStack(spacing: 10) {
                    if showVideoCompare {
                        BeforeAfterSlider(
                            beforeImage: res.beforeImage,
                            afterImage: res.afterImage,
                            scaleLabel: res.scaleLabel
                        )
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    } else {
                        VideoPlayer(player: avPlayer)
                            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 16, style: .continuous)
                                    .stroke(DarkroomPalette.hairline, lineWidth: 0.75)
                            )
                            .onAppear {
                                if avPlayer == nil {
                                    let p = AVPlayer(url: videoURL)
                                    avPlayer = p
                                    p.play()
                                }
                            }
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }

                    // View switch: Play enhanced video / Compare first frame
                    HStack(spacing: 4) {
                        Button {
                            showVideoCompare = false
                            avPlayer?.play()
                        } label: {
                            Label("播放成片", systemImage: "play.fill")
                                .font(.system(size: 12, weight: .semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                                .background(!showVideoCompare ? DarkroomPalette.accent : Color.clear, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                                .foregroundStyle(!showVideoCompare ? DarkroomPalette.accentInk : .white.opacity(0.65))
                        }
                        Button {
                            avPlayer?.pause()
                            showVideoCompare = true
                        } label: {
                            Label("首帧对比", systemImage: "slider.horizontal.below.rectangle")
                                .font(.system(size: 12, weight: .semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                                .background(showVideoCompare ? DarkroomPalette.accent : Color.clear, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                                .foregroundStyle(showVideoCompare ? DarkroomPalette.accentInk : .white.opacity(0.65))
                        }
                    }
                    .padding(3)
                    .background(DarkroomPalette.surface, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(DarkroomPalette.hairline, lineWidth: 0.6))
                }
            } else {
                BeforeAfterSlider(
                    beforeImage: res.beforeImage,
                    afterImage: res.afterImage,
                    scaleLabel: res.scaleLabel
                )
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            HStack(spacing: 8) {
                metricBadge("\(res.originalSizeText) → \(res.enhancedSizeText)")
                if let fc = res.frameCount {
                    metricBadge("\(fc) 帧")
                }
                metricBadge(String(format: "%.1fs", res.elapsedSeconds), highlighted: true)
                Spacer()
            }

            HStack(spacing: 10) {
                Button {
                    Task { await saveResultToPhotos(res) }
                } label: {
                    Label("保存", systemImage: "square.and.arrow.down")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(DarkroomPalette.accent, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        .foregroundStyle(DarkroomPalette.accentInk)
                }

                if let videoURL = res.videoURL {
                    ShareLink(item: videoURL) {
                        Label("分享", systemImage: "square.and.arrow.up")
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
                        item: Image(uiImage: res.afterImage),
                        preview: SharePreview("清帧", image: Image(uiImage: res.afterImage))
                    ) {
                        Label("分享", systemImage: "square.and.arrow.up")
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

            if let toastMessage {
                Label(toastMessage, systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(DarkroomPalette.accent)
            }
        }
        .padding(16)
    }

    // MARK: - Processing Overlay

    private var processingOverlay: some View {
        ZStack {
            Color.black.opacity(0.65).ignoresSafeArea()
            VStack(spacing: 16) {
                if let prog = session.progress {
                    HStack {
                        Text(prog.stage)
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(.white)
                        Spacer()
                        Text(String(format: "%.0f%%", prog.fraction * 100))
                            .font(.system(size: 13, weight: .semibold, design: .monospaced))
                            .foregroundStyle(DarkroomPalette.accent)
                    }
                    .frame(width: 240)

                    ProgressView(value: prog.fraction)
                        .progressViewStyle(.linear)
                        .tint(DarkroomPalette.accent)
                        .frame(width: 240)

                    HStack {
                        Text(String(format: "已用 %.1fs", prog.elapsedSeconds))
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.white.opacity(0.45))
                        Spacer()
                        Button("取消") {
                            session.cancel()
                        }
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.white.opacity(0.75))
                    }
                    .frame(width: 240)
                } else {
                    ProgressView()
                        .tint(DarkroomPalette.accent)
                    Text(processingText)
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(.white)
                }
            }
            .padding(22)
            .background(DarkroomPalette.surface, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .stroke(Color.white.opacity(0.12), lineWidth: 0.75)
            )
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
        if let data = try? await item.loadTransferable(type: Data.self),
           let image = UIImage(data: data) {
            selectedMedia = .image(image)
            return
        }
        if let movie = try? await item.loadTransferable(type: VideoTransferable.self) {
            await loadVideoMetadata(url: movie.url)
        }
    }

    private func loadFromFileURL(_ url: URL) async {
        toastMessage = nil
        let accessing = url.startAccessingSecurityScopedResource()
        defer { if accessing { url.stopAccessingSecurityScopedResource() } }

        let ext = url.pathExtension.lowercased()
        if ["mp4", "mov", "m4v"].contains(ext) {
            let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(url.lastPathComponent)
            try? FileManager.default.removeItem(at: tmp)
            if (try? FileManager.default.copyItem(at: url, to: tmp)) != nil {
                await loadVideoMetadata(url: tmp)
            }
        } else if let data = try? Data(contentsOf: url), let img = UIImage(data: data) {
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
            saveError = "无法读取该视频，请换一个文件重试"
        }
    }

    private func runEnhance() async {
        guard let media = selectedMedia else { return }
        toastMessage = nil

        guard let pkgURL = modelManager.packageURL else {
            saveError = "请先点击右上角导入离线资源"
            return
        }

        switch media {
        case .video(let url, _, let w, let h, _, _):
            let origSizeText = "\(w)×\(h)"
            isProcessing = true
            processingText = "正在准备视频…"
            do {
                let out = try await session.runVideoSuperResolution(
                    packageURL: pkgURL,
                    inputURL: url,
                    scale: config.scale,
                    seed: config.seed
                )
                isProcessing = false
                showVideoCompare = false
                avPlayer?.pause()
                avPlayer = AVPlayer(url: out.outputVideoURL)
                result = EnhancedResult(
                    mediaKind: .video,
                    beforeImage: out.beforeFrame,
                    afterImage: out.afterFrame,
                    originalSizeText: origSizeText,
                    enhancedSizeText: "\(out.outSize.w)×\(out.outSize.h)",
                    scaleLabel: config.scale.label,
                    elapsedSeconds: out.elapsed,
                    videoURL: out.outputVideoURL,
                    frameCount: out.frameCount
                )
            } catch {
                isProcessing = false
                saveError = error.localizedDescription
            }

        case .image(let inputImage):
            let origSizeText = "\(Int(inputImage.size.width * inputImage.scale))×\(Int(inputImage.size.height * inputImage.scale))"
            let tileSize = session.selectMaxSafeTileSize()
            isProcessing = true
            processingText = "正在准备画面…"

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
            } else {
                try await MediaEnhancer.saveImageToPhotos(res.afterImage)
            }
            toastMessage = "已保存到相册"
        } catch {
            saveError = error.localizedDescription
        }
    }
}

/// Precision corner bracket reticle drawn inside the viewfinder stage.
private struct ViewfinderReticle: View {
    var length: CGFloat = 14
    var thickness: CGFloat = 1.25
    var color: Color = .white.opacity(0.35)

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            Path { p in
                // Top-left
                p.move(to: CGPoint(x: 0, y: length))
                p.addLine(to: CGPoint(x: 0, y: 0))
                p.addLine(to: CGPoint(x: length, y: 0))
                // Top-right
                p.move(to: CGPoint(x: w - length, y: 0))
                p.addLine(to: CGPoint(x: w, y: 0))
                p.addLine(to: CGPoint(x: w, y: length))
                // Bottom-left
                p.move(to: CGPoint(x: 0, y: h - length))
                p.addLine(to: CGPoint(x: 0, y: h))
                p.addLine(to: CGPoint(x: length, y: h))
                // Bottom-right
                p.move(to: CGPoint(x: w - length, y: h))
                p.addLine(to: CGPoint(x: w, y: h))
                p.addLine(to: CGPoint(x: w, y: h - length))
            }
            .stroke(color, lineWidth: thickness)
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
