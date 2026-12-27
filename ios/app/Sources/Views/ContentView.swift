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
        }
    }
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
    let modeNote: String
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
    @State private var processingText = "正在增强画质…"
    @State private var processingProgress: Double = 0.0

    @State private var toastMessage: String?
    @State private var saveError: String?

    var body: some View {
        NavigationStack {
            ZStack {
                LinearGradient(
                    colors: [Color(.systemGroupedBackground), Color(.secondarySystemGroupedBackground)],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .ignoresSafeArea()

                if let result {
                    resultView(result)
                        .transition(.opacity.combined(with: .scale(scale: 0.98)))
                } else {
                    homeView
                }

                if isProcessing {
                    processingOverlay
                        .transition(.opacity)
                }
            }
            .animation(.easeInOut(duration: 0.25), value: result != nil)
            .animation(.easeInOut(duration: 0.2), value: isProcessing)
            .navigationTitle(result == nil ? "ReCaVSR" : "超分对比")
            .navigationBarTitleDisplayMode(result == nil ? .large : .inline)
            .toolbar {
                if result != nil {
                    ToolbarItem(placement: .topBarLeading) {
                        Button("返回") {
                            result = nil
                        }
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showSettings = true
                    } label: {
                        ZStack(alignment: .topTrailing) {
                            Image(systemName: "gearshape.fill")
                                .font(.body)
                            Circle()
                                .fill(modelBadgeColor)
                                .frame(width: 8, height: 8)
                                .offset(x: 3, y: -2)
                        }
                    }
                }
            }
            .sheet(isPresented: $showSettings) {
                SettingsSheet(colorFix: $config.colorFix, previewOnly: $config.previewOnly)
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

    // MARK: - Home View

    private var homeView: some View {
        ScrollView {
            VStack(spacing: 18) {
                mediaStageCard
                    .padding(.top, 6)

                controlsCard

                primaryActionButton

                if let demoLR = UIImage(named: "demo_b0_lr"),
                   let demoSR = UIImage(named: "demo_b0_sr") {
                    Button {
                        result = EnhancedResult(
                            mediaKind: .image,
                            beforeImage: demoLR,
                            afterImage: demoSR,
                            originalSizeText: "160×120",
                            enhancedSizeText: "640×480",
                            scaleLabel: "4×",
                            elapsedSeconds: 7.96,
                            videoURL: nil,
                            modeNote: "真实 ReCaVSR Metal 引擎输出（B0 golden latent + FlashDecoder-S 12+2 层解码，7.96s @ Apple M5）。拖动滑块对比斜带锯齿与文字锐度！"
                        )
                    } label: {
                        Label("查看 ReCaVSR 4× 真实解码样张对比", systemImage: "sparkles.rectangle.stack")
                            .font(.subheadline.weight(.medium))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    }
                }

                if let toastMessage {
                    Label(toastMessage, systemImage: "checkmark.circle.fill")
                        .font(.footnote.weight(.medium))
                        .foregroundStyle(.green)
                        .padding(.top, 2)
                }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 28)
        }
    }

    @ViewBuilder
    private var mediaStageCard: some View {
        if let media = selectedMedia {
            VStack(spacing: 12) {
                ZStack(alignment: .topTrailing) {
                    switch media {
                    case .image(let img):
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFit()
                            .frame(maxWidth: .infinity)
                            .frame(height: 310)
                            .background(Color.black.opacity(0.06))
                            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
                    case .video(_, let thumb, _, _, _, _):
                        ZStack {
                            if let thumb {
                                Image(uiImage: thumb)
                                    .resizable()
                                    .scaledToFit()
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 310)
                            } else {
                                Color.black.opacity(0.85)
                                    .frame(height: 310)
                            }
                            Image(systemName: "play.circle.fill")
                                .font(.system(size: 56))
                                .foregroundStyle(.white.opacity(0.9))
                                .shadow(radius: 8)
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
                    }

                    Button {
                        selectedMedia = nil
                        pickerItem = nil
                        toastMessage = nil
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.title2)
                            .symbolRenderingMode(.palette)
                            .foregroundStyle(.white, .black.opacity(0.55))
                    }
                    .padding(10)
                }

                // Metadata strip
                HStack(spacing: 10) {
                    switch media {
                    case .image(let img):
                        let w = Int(img.size.width * img.scale)
                        let h = Int(img.size.height * img.scale)
                        infoChip(icon: "photo", text: "照片")
                        infoChip(icon: "aspectratio", text: "\(w) × \(h)")
                        infoChip(icon: "arrow.up.left.and.arrow.down.right", text: "目标 \(w * Int(config.scale.rawValue)) × \(h * Int(config.scale.rawValue))")
                    case .video(_, _, let w, let h, let dur, let hasAudio):
                        infoChip(icon: "video", text: String(format: "%.1fs", dur))
                        infoChip(icon: "aspectratio", text: "\(w) × \(h)")
                        if hasAudio {
                            infoChip(icon: "speaker.wave.2.fill", text: "保留音轨")
                        }
                    }
                    Spacer()
                }
            }
        } else {
            VStack(spacing: 18) {
                ZStack {
                    Circle()
                        .fill(
                            LinearGradient(
                                colors: [Color.blue.opacity(0.18), Color.purple.opacity(0.18)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .frame(width: 84, height: 84)
                    Image(systemName: "sparkles.rectangle.stack.fill")
                        .font(.system(size: 36))
                        .foregroundStyle(
                            LinearGradient(
                                colors: [.blue, .indigo],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                }

                VStack(spacing: 6) {
                    Text("让照片与视频更清晰")
                        .font(.title3.weight(.bold))
                    Text("从相册或文件夹选择素材，支持 2× / 4× 超分辨率增强与前后对比")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 12)
                }

                HStack(spacing: 12) {
                    PhotosPicker(selection: $pickerItem, matching: .any(of: [.images, .videos])) {
                        Label("打开相册", systemImage: "photo.on.rectangle.angled")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 13)
                            .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .foregroundStyle(.white)
                    }

                    Button {
                        showFileImporter = true
                    } label: {
                        Label("选择文件", systemImage: "folder")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 13)
                            .background(Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .foregroundStyle(.primary)
                    }
                }
                .padding(.top, 4)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 36)
            .frame(maxWidth: .infinity)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 24, style: .continuous)
                    .stroke(Color.primary.opacity(0.06), lineWidth: 1)
            )
        }
    }

    private var controlsCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("超分倍率")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                if case .ready = modelManager.state {
                    Label("本地模型已就绪", systemImage: "checkmark.circle.fill")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.green)
                } else {
                    Button {
                        showSettings = true
                    } label: {
                        Label("导入模型", systemImage: "arrow.down.circle")
                            .font(.caption.weight(.medium))
                    }
                }
            }

            HStack(spacing: 10) {
                ForEach(SRScale.allCases) { s in
                    let active = (config.scale == s)
                    Button {
                        config.scale = s
                    } label: {
                        VStack(spacing: 2) {
                            Text(s.label)
                                .font(.headline.weight(.bold))
                            Text(s == .x2 ? "快速均衡" : "极致清晰")
                                .font(.caption2)
                                .opacity(active ? 0.9 : 0.7)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 11)
                        .background(
                            active ? Color.accentColor : Color(.tertiarySystemFill),
                            in: RoundedRectangle(cornerRadius: 14, style: .continuous)
                        )
                        .foregroundStyle(active ? .white : .primary)
                    }
                }
            }

            Divider()

            HStack {
                Label("色彩优化", systemImage: "wand.and.stars")
                    .font(.subheadline)
                Spacer()
                Picker("色彩优化", selection: $config.colorFix) {
                    ForEach(SRColorFix.allCases) { c in
                        Text(c.label).tag(c)
                    }
                }
                .labelsHidden()
            }

            Divider()

            HStack {
                Label("分片尺寸", systemImage: "square.grid.2x2")
                    .font(.subheadline)
                Spacer()
                Picker("分片尺寸", selection: $config.tileSize) {
                    Text("512").tag(512)
                    Text("768").tag(768)
                    Text("1024").tag(1024)
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 210)
            }

            Divider()

            Toggle(isOn: $config.previewOnly) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("仅处理中心分片（快速预览）")
                        .font(.subheadline)
                    Text("关闭则自动分片（\(config.tileSize)×\(config.tileSize)）并 96px 羽化无缝拼接")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
    }

    private var primaryActionButton: some View {
        Button {
            Task { await runEnhance() }
        } label: {
            Label(
                selectedMedia == nil ? "请先选择照片或视频" : "开始 \(config.scale.label) 超分增强",
                systemImage: "sparkles"
            )
            .font(.headline.weight(.semibold))
            .frame(maxWidth: .infinity)
            .padding(.vertical, 16)
            .background(
                selectedMedia == nil
                    ? LinearGradient(colors: [.gray.opacity(0.4), .gray.opacity(0.4)], startPoint: .leading, endPoint: .trailing)
                    : LinearGradient(colors: [.blue, .indigo], startPoint: .leading, endPoint: .trailing),
                in: RoundedRectangle(cornerRadius: 16, style: .continuous)
            )
            .foregroundStyle(.white)
            .shadow(color: selectedMedia == nil ? .clear : .blue.opacity(0.28), radius: 10, x: 0, y: 5)
        }
        .disabled(selectedMedia == nil || isProcessing)
    }

    // MARK: - Result Comparison View

    private func resultView(_ res: EnhancedResult) -> some View {
        VStack(spacing: 14) {
            BeforeAfterSlider(
                beforeImage: res.beforeImage,
                afterImage: res.afterImage,
                scaleLabel: res.scaleLabel
            )
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            HStack(spacing: 8) {
                infoChip(icon: "arrow.right", text: "\(res.originalSizeText) → \(res.enhancedSizeText)")
                infoChip(icon: "clock", text: String(format: "%.2fs", res.elapsedSeconds))
                Spacer()
            }

            Text(res.modeNote)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)

            HStack(spacing: 12) {
                Button {
                    Task { await saveResultToPhotos(res) }
                } label: {
                    Label("保存到相册", systemImage: "square.and.arrow.down")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .foregroundStyle(.white)
                }

                ShareLink(item: Image(uiImage: res.afterImage), preview: SharePreview("ReCaVSR 超分结果", image: Image(uiImage: res.afterImage))) {
                    Label("分享", systemImage: "square.and.arrow.up")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .foregroundStyle(.primary)
                }
            }

            if let toastMessage {
                Label(toastMessage, systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.green)
            }
        }
        .padding(16)
    }

    // MARK: - Processing Overlay

    private var processingOverlay: some View {
        ZStack {
            Color.black.opacity(0.35).ignoresSafeArea()
            VStack(spacing: 14) {
                if let prog = session.progress {
                    ProgressView(value: prog.fraction)
                        .progressViewStyle(.linear)
                        .frame(width: 240)
                    Text(prog.stage)
                        .font(.subheadline.weight(.semibold))
                    HStack {
                        Text(String(format: "%.0f%%", prog.fraction * 100))
                        Spacer()
                        Text(String(format: "已用 %.1fs", prog.elapsedSeconds))
                    }
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .frame(width: 240)
                    Button("取消", role: .destructive) {
                        session.cancel()
                    }
                    .font(.footnote.weight(.medium))
                } else {
                    ProgressView()
                    Text(processingText)
                        .font(.subheadline.weight(.semibold))
                }
            }
            .padding(24)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        }
    }

    private func infoChip(icon: String, text: String) -> some View {
        Label(text, systemImage: icon)
            .font(.caption.weight(.medium))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color(.tertiarySystemFill), in: Capsule())
    }

    private var modelBadgeColor: Color {
        if case .ready = modelManager.state { return .green }
        return .orange
    }

    // MARK: - Actions

    private func loadFromPhotosPicker(_ item: PhotosPickerItem) async {
        toastMessage = nil
        if let data = try? await item.loadTransferable(type: Data.self),
           let image = UIImage(data: data) {
            selectedMedia = .image(image)
            return
        }
        // Try loading as video movie URL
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
            saveError = "无法读取视频：\(error.localizedDescription)"
        }
    }

    private func runEnhance() async {
        guard let media = selectedMedia else { return }
        toastMessage = nil

        guard let pkgURL = modelManager.packageURL else {
            saveError = "请先在右上角「设置」中导入 recavsr_ios_v2_hybrid.bin 模型包后再运行真实推理。"
            return
        }

        let inputImage: UIImage
        let origSizeText: String
        let videoURL: URL?
        let kind: SRMediaKind

        switch media {
        case .image(let img):
            inputImage = img
            origSizeText = "\(Int(img.size.width * img.scale))×\(Int(img.size.height * img.scale))"
            videoURL = nil
            kind = .image
        case .video(let url, let thumb, let w, let h, _, _):
            guard let frame = thumb else {
                saveError = "无法提取视频首帧。"
                return
            }
            inputImage = frame
            origSizeText = "\(w)×\(h)"
            videoURL = url
            kind = .video
        }

        // Use overlapping 512/768/1024 tiles + 96 px feather blending (matching sr_image_tiled.py).
        // Toggle "快速预览模式" in Settings to run only the center tile for fast verification.
        let tileSize = config.tileSize
        let srcW = max(1, Int((inputImage.size.width * inputImage.scale).rounded()))
        let srcH = max(1, Int((inputImage.size.height * inputImage.scale).rounded()))
        let plan = ImageTilePipeline.buildPlan(
            inputWidth: srcW,
            inputHeight: srcH,
            scale: config.scale,
            tileSize: tileSize,
            minOverlap: SRConstants.defaultMinOverlap
        )
        let previewSingle = config.previewOnly
        let plannedTiles = previewSingle ? 1 : plan.tiles.count
        isProcessing = true
        processingText = "正在启动分片推理（共 \(plannedTiles) 片）…"

        do {
            let out = try await session.runTiledSuperResolution(
                packageURL: pkgURL,
                inputImage: inputImage,
                scale: config.scale,
                tileSize: tileSize,
                minOverlap: SRConstants.defaultMinOverlap,
                feather: SRConstants.defaultFeather,
                previewSingleTile: previewSingle,
                seed: config.seed
            )
            isProcessing = false
            result = EnhancedResult(
                mediaKind: kind,
                beforeImage: out.before,
                afterImage: out.after,
                originalSizeText: origSizeText,
                enhancedSizeText: "\(out.outSize.w)×\(out.outSize.h)",
                scaleLabel: config.scale.label,
                elapsedSeconds: out.elapsed,
                videoURL: videoURL,
                modeNote: String(
                    format: "真实 ReCaVSR 45 层分片推理完成（%@%d 个 %d×%d 分片 + 96px 羽化拼接，耗时 %.1fs）。",
                    previewSingle ? "中心单分片预览 · " : "",
                    out.tileCount,
                    tileSize,
                    tileSize,
                    out.elapsed
                )
            )
        } catch {
            isProcessing = false
            saveError = error.localizedDescription
        }
    }

    private func saveResultToPhotos(_ res: EnhancedResult) async {
        do {
            try await MediaEnhancer.saveImageToPhotos(res.afterImage)
            toastMessage = "已保存到相册"
        } catch {
            saveError = error.localizedDescription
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
