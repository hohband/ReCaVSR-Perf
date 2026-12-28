import SwiftUI
import AVFoundation
import PhotosUI

// MARK: - Synchronized Dual-Video Playback Controller

/// Manages either a single original video or a synchronized (original + enhanced) video pair
/// inside the unified preview stage, supporting Play, Pause, Stop, scrubbing, and audio control.
@MainActor
final class SyncedVideoController: ObservableObject {
    @Published private(set) var beforePlayer: AVPlayer?
    @Published private(set) var afterPlayer: AVPlayer?
    @Published private(set) var isPlaying = false
    @Published private(set) var currentTime: Double = 0
    @Published private(set) var duration: Double = 0
    @Published var isMuted = false {
        didSet { applyMuteState() }
    }

    private var beforeURL: URL?
    private var afterURL: URL?
    nonisolated(unsafe) private var observedPlayer: AVPlayer?
    nonisolated(unsafe) private var timeObserver: Any?
    nonisolated(unsafe) private var endObserver: NSObjectProtocol?
    private var isScrubbing = false

    deinit {
        if let obs = timeObserver, let p = observedPlayer {
            p.removeTimeObserver(obs)
        }
        if let endObserver {
            NotificationCenter.default.removeObserver(endObserver)
        }
    }

    func configure(beforeURL: URL?, afterURL: URL?, knownDuration: Double = 0) {
        if self.beforeURL == beforeURL && self.afterURL == afterURL {
            if knownDuration > 0 && duration <= 0 {
                duration = knownDuration
            }
            return
        }

        let wasPlaying = isPlaying
        let prevTime = currentTime

        teardown()
        self.beforeURL = beforeURL
        self.afterURL = afterURL
        self.duration = max(0, knownDuration)

        guard let beforeURL else { return }

        let bp = AVPlayer(url: beforeURL)
        bp.actionAtItemEnd = .none
        self.beforePlayer = bp

        if let afterURL {
            let ap = AVPlayer(url: afterURL)
            ap.actionAtItemEnd = .none
            self.afterPlayer = ap
        }

        applyMuteState()
        attachObservers(to: bp)

        Task {
            let asset = AVURLAsset(url: beforeURL)
            if let dur = try? await asset.load(.duration) {
                let sec = CMTimeGetSeconds(dur)
                if sec.isFinite && sec > 0 {
                    self.duration = sec
                }
            }
        }

        if prevTime > 0 && afterURL != nil {
            seek(to: min(prevTime, max(0, duration)), resumeIfPlaying: wasPlaying)
        } else if afterURL != nil {
            // Auto-start synchronized playback when enhanced video arrives
            play()
        }
    }

    func play() {
        guard let bp = beforePlayer else { return }
        if duration > 0 && currentTime >= duration - 0.08 {
            seek(to: 0, resumeIfPlaying: false)
        }
        let targetTime = bp.currentTime()
        if let ap = afterPlayer {
            ap.seek(to: targetTime, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] _ in
                Task { @MainActor in
                    guard let self else { return }
                    self.beforePlayer?.play()
                    self.afterPlayer?.play()
                    self.isPlaying = true
                }
            }
        } else {
            bp.play()
            isPlaying = true
        }
    }

    func pause() {
        beforePlayer?.pause()
        afterPlayer?.pause()
        isPlaying = false
    }

    func togglePlayPause() {
        if isPlaying { pause() } else { play() }
    }

    /// Stops playback and resets playhead to 00:00.
    func stop() {
        pause()
        seek(to: 0, resumeIfPlaying: false)
    }

    func beginScrubbing() {
        isScrubbing = true
        beforePlayer?.pause()
        afterPlayer?.pause()
    }

    func scrub(to seconds: Double) {
        let clamped = max(0, min(seconds, max(0.01, duration)))
        currentTime = clamped
        let cm = CMTime(seconds: clamped, preferredTimescale: 600)
        beforePlayer?.seek(to: cm, toleranceBefore: .zero, toleranceAfter: .zero)
        afterPlayer?.seek(to: cm, toleranceBefore: .zero, toleranceAfter: .zero)
    }

    func endScrubbing(resume: Bool) {
        isScrubbing = false
        if resume {
            play()
        } else {
            isPlaying = false
        }
    }

    func seek(to seconds: Double, resumeIfPlaying: Bool) {
        let clamped = max(0, min(seconds, max(0.01, duration)))
        currentTime = clamped
        let cm = CMTime(seconds: clamped, preferredTimescale: 600)
        beforePlayer?.seek(to: cm, toleranceBefore: .zero, toleranceAfter: .zero)
        afterPlayer?.seek(to: cm, toleranceBefore: .zero, toleranceAfter: .zero)
        if resumeIfPlaying {
            play()
        }
    }

    func teardown() {
        if let obs = timeObserver, let p = observedPlayer ?? beforePlayer {
            p.removeTimeObserver(obs)
        }
        timeObserver = nil
        observedPlayer = nil
        if let endObserver {
            NotificationCenter.default.removeObserver(endObserver)
        }
        endObserver = nil
        beforePlayer?.pause()
        afterPlayer?.pause()
        beforePlayer = nil
        afterPlayer = nil
        beforeURL = nil
        afterURL = nil
        isPlaying = false
        currentTime = 0
        duration = 0
    }

    private func applyMuteState() {
        if afterPlayer != nil {
            // Play audio only from the enhanced video (or mute both when user mutes)
            beforePlayer?.isMuted = true
            afterPlayer?.isMuted = isMuted
        } else {
            beforePlayer?.isMuted = isMuted
        }
    }

    private func attachObservers(to player: AVPlayer) {
        observedPlayer = player
        let interval = CMTime(seconds: 1.0 / 30.0, preferredTimescale: 600)
        timeObserver = player.addPeriodicTimeObserver(forInterval: interval, queue: .main) { [weak self] time in
            Task { @MainActor in
                guard let self, !self.isScrubbing else { return }
                let sec = CMTimeGetSeconds(time)
                if sec.isFinite && sec >= 0 {
                    self.currentTime = sec
                }
                // Keep dual players tightly synchronized (correct drift > 50 ms)
                if self.isPlaying, let ap = self.afterPlayer {
                    let aSec = CMTimeGetSeconds(ap.currentTime())
                    if aSec.isFinite && abs(aSec - sec) > 0.05 {
                        ap.seek(to: time, toleranceBefore: .zero, toleranceAfter: .zero)
                    }
                }
            }
        }

        endObserver = NotificationCenter.default.addObserver(
            forName: .AVPlayerItemDidPlayToEndTime,
            object: player.currentItem,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.seek(to: 0, resumeIfPlaying: self.isPlaying)
            }
        }
    }
}

// MARK: - Chrome-free AVPlayerLayer Surface

/// Lightweight platform view representable wrapping AVPlayerLayer so video supports SwiftUI
/// zoom/pan transforms and clean left/right split masking with zero native player chrome.
#if os(iOS)
private struct VideoLayerView: UIViewRepresentable {
    let player: AVPlayer

    func makeUIView(context: Context) -> PlayerHostView {
        let view = PlayerHostView()
        view.backgroundColor = .clear
        view.playerLayer.videoGravity = .resizeAspect
        view.playerLayer.player = player
        return view
    }

    func updateUIView(_ uiView: PlayerHostView, context: Context) {
        if uiView.playerLayer.player !== player {
            uiView.playerLayer.player = player
        }
        uiView.playerLayer.videoGravity = .resizeAspect
    }

    final class PlayerHostView: UIView {
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
    }
}
#elseif os(macOS)
private struct VideoLayerView: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> PlayerHostView {
        let view = PlayerHostView()
        view.wantsLayer = true
        view.layer = AVPlayerLayer()
        view.playerLayer.videoGravity = .resizeAspect
        view.playerLayer.player = player
        return view
    }

    func updateNSView(_ nsView: PlayerHostView, context: Context) {
        if nsView.playerLayer.player !== player {
            nsView.playerLayer.player = player
        }
        nsView.playerLayer.videoGravity = .resizeAspect
    }

    final class PlayerHostView: NSView {
        var playerLayer: AVPlayerLayer {
            if let existing = layer as? AVPlayerLayer {
                return existing
            }
            let pl = AVPlayerLayer()
            layer = pl
            return pl
        }
        override func makeBackingLayer() -> CALayer { AVPlayerLayer() }
    }
}
#endif

// MARK: - Processing Animations (Mosaic Shimmer & Tile Stitching)

/// Renders the tile grid, "mosaic shimmer" (马赛克闪动) on active tile(s),
/// and the seam-fusing stitching animation (分片拼接动画) aligned to the fitted media rect.
private struct LiveProcessingOverlay: View {
    let preview: SRLivePreview
    let fittedRect: CGRect

    private let accent = Color(red: 1.0, green: 0.62, blue: 0.04)

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            Canvas { context, _ in
                guard fittedRect.width > 4, fittedRect.height > 4 else { return }

                switch preview.stitchPhase {
                case .idle, .completed:
                    break

                case .processingTiles:
                    drawTileGridAndMosaic(context: &context, time: t)

                case .stitching(let progress):
                    drawStitchingAnimation(context: &context, time: t, progress: progress)
                }
            }
        }
        .allowsHitTesting(false)
    }

    private func rectForNormalized(_ nr: CGRect) -> CGRect {
        CGRect(
            x: fittedRect.minX + nr.minX * fittedRect.width,
            y: fittedRect.minY + nr.minY * fittedRect.height,
            width: nr.width * fittedRect.width,
            height: nr.height * fittedRect.height
        )
    }

    private func drawTileGridAndMosaic(context: inout GraphicsContext, time: Double) {
        let tiles = preview.tiles.isEmpty
            ? [SRTileRect(id: 0, row: 0, col: 0, normalizedRect: CGRect(x: 0, y: 0, width: 1, height: 1), blendLeft: false, blendRight: false, blendTop: false, blendBottom: false)]
            : preview.tiles

        let isMultiTile = tiles.count > 1

        // 1. Subtle grid outlines for pending & completed tiles
        if isMultiTile {
            for tile in tiles {
                let r = rectForNormalized(tile.normalizedRect)
                if preview.completedTileIndices.contains(tile.id) {
                    let borderPath = Path(r.insetBy(dx: 0.5, dy: 0.5))
                    context.stroke(borderPath, with: .color(accent.opacity(0.35)), lineWidth: 0.9)
                } else if !preview.activeTileIndices.contains(tile.id) {
                    let borderPath = Path(r.insetBy(dx: 0.5, dy: 0.5))
                    context.stroke(
                        borderPath,
                        with: .color(Color.white.opacity(0.16)),
                        style: StrokeStyle(lineWidth: 0.7, dash: [4, 4])
                    )
                }
            }
        }

        // 2. Mosaic shimmer ("马赛克"闪动) strictly inside each active tile rect
        let tick = UInt64(max(0.0, floor(time.truncatingRemainder(dividingBy: 100_000.0) * 10.0)))
        let fracPhase = time * 4.5

        for tile in tiles where preview.activeTileIndices.contains(tile.id) {
            let r = rectForNormalized(tile.normalizedRect)
            guard r.width > 4, r.height > 4 else { continue }

            // Dynamic cell size so small & large tiles both show a crisp mosaic grid
            let cellSize = max(9.0, min(16.0, min(r.width, r.height) / 10.0))
            let cols = max(1, Int(ceil(r.width / cellSize)))
            let rows = max(1, Int(ceil(r.height / cellSize)))
            let cw = r.width / CGFloat(cols)
            let ch = r.height / CGFloat(rows)

            // Diagonal sweep wave across the tile
            let wavePos = (time * 1.15).truncatingRemainder(dividingBy: 1.6) - 0.3
            let uTileId = UInt64(bitPattern: Int64(tile.id))

            for row in 0..<rows {
                let uRow = UInt64(row)
                for col in 0..<cols {
                    let uCol = UInt64(col)
                    let u = (Double(col) + 0.5) / Double(cols)
                    let v = (Double(row) + 0.5) / Double(rows)
                    let diag = (u * 0.65 + v * 0.35)
                    let waveBoost = exp(-pow((diag - wavePos) * 5.2, 2.0))

                    // Fast deterministic pseudo-random shimmer per mosaic block (unsigned wrapping arithmetic)
                    var h = uCol &* 374761393 &+ uRow &* 668265263 &+ (tick &+ uTileId &* 13) &* 2147483647
                    h = (h ^ (h >> 13)) &* 1274126177
                    let rnd = Double((h ^ (h >> 16)) & 0xFF) / 255.0
                    let pulse = 0.5 + 0.5 * sin(fracPhase + rnd * 6.28318)

                    let alpha = min(0.62, 0.06 + rnd * 0.24 * pulse + waveBoost * 0.30)
                    let cellRect = CGRect(
                        x: r.minX + CGFloat(col) * cw + 0.6,
                        y: r.minY + CGFloat(row) * ch + 0.6,
                        width: max(1, cw - 1.2),
                        height: max(1, ch - 1.2)
                    )

                    let isAmberCell = (rnd > 0.70 || waveBoost > 0.45)
                    let fillColor = isAmberCell
                        ? accent.opacity(alpha * 0.85)
                        : Color.white.opacity(alpha * 0.55)
                    context.fill(Path(cellRect), with: .color(fillColor))
                }
            }

            // Active tile border & precision corner brackets
            let outer = r.insetBy(dx: 0.75, dy: 0.75)
            context.stroke(Path(outer), with: .color(accent.opacity(0.85)), lineWidth: 1.4)

            let bLen = min(14.0, min(r.width, r.height) * 0.22)
            var brackets = Path()
            // TL
            brackets.move(to: CGPoint(x: outer.minX, y: outer.minY + bLen))
            brackets.addLine(to: CGPoint(x: outer.minX, y: outer.minY))
            brackets.addLine(to: CGPoint(x: outer.minX + bLen, y: outer.minY))
            // TR
            brackets.move(to: CGPoint(x: outer.maxX - bLen, y: outer.minY))
            brackets.addLine(to: CGPoint(x: outer.maxX, y: outer.minY))
            brackets.addLine(to: CGPoint(x: outer.maxX, y: outer.minY + bLen))
            // BL
            brackets.move(to: CGPoint(x: outer.minX, y: outer.maxY - bLen))
            brackets.addLine(to: CGPoint(x: outer.minX, y: outer.maxY))
            brackets.addLine(to: CGPoint(x: outer.minX + bLen, y: outer.maxY))
            // BR
            brackets.move(to: CGPoint(x: outer.maxX - bLen, y: outer.maxY))
            brackets.addLine(to: CGPoint(x: outer.maxX, y: outer.maxY))
            brackets.addLine(to: CGPoint(x: outer.maxX, y: outer.maxY - bLen))
            context.stroke(brackets, with: .color(Color.white.opacity(0.95)), lineWidth: 2.0)
        }
    }

    private func drawStitchingAnimation(context: inout GraphicsContext, time: Double, progress: Double) {
        let p = max(0.0, min(1.0, progress))
        let fadeOut = 1.0 - max(0.0, (p - 0.65) / 0.35)
        let pulse = 0.75 + 0.25 * sin(time * 12.0)

        // 1. Feather-blend seam bands contracting & fusing along every tile overlap
        for seam in preview.seamBands {
            let r = rectForNormalized(seam.normalizedRect)
            guard r.width > 0.5, r.height > 0.5 else { continue }

            // Band narrows as the feather blend fuses
            let shrink = CGFloat(0.25 + 0.75 * (1.0 - p))
            let bandRect: CGRect
            let startPt: CGPoint
            let endPt: CGPoint
            if seam.isVertical {
                let w = max(2.0, r.width * shrink)
                bandRect = CGRect(x: r.midX - w * 0.5, y: r.minY, width: w, height: r.height)
                startPt = CGPoint(x: bandRect.minX, y: bandRect.midY)
                endPt = CGPoint(x: bandRect.maxX, y: bandRect.midY)
            } else {
                let h = max(2.0, r.height * shrink)
                bandRect = CGRect(x: r.minX, y: r.midY - h * 0.5, width: r.width, height: h)
                startPt = CGPoint(x: bandRect.midX, y: bandRect.minY)
                endPt = CGPoint(x: bandRect.midX, y: bandRect.maxY)
            }

            let grad = Gradient(colors: [
                accent.opacity(0.0),
                accent.opacity(0.55 * fadeOut * pulse),
                Color.white.opacity(0.85 * fadeOut),
                accent.opacity(0.55 * fadeOut * pulse),
                accent.opacity(0.0),
            ])
            context.fill(
                Path(bandRect),
                with: .linearGradient(grad, startPoint: startPt, endPoint: endPt)
            )

            // Traveling bright fusion spark along the seam
            var seamLine = Path()
            let sparkCenter: CGPoint
            if seam.isVertical {
                seamLine.move(to: CGPoint(x: r.midX, y: r.minY))
                seamLine.addLine(to: CGPoint(x: r.midX, y: r.maxY))
                sparkCenter = CGPoint(x: r.midX, y: r.minY + r.height * CGFloat(p))
            } else {
                seamLine.move(to: CGPoint(x: r.minX, y: r.midY))
                seamLine.addLine(to: CGPoint(x: r.maxX, y: r.midY))
                sparkCenter = CGPoint(x: r.minX + r.width * CGFloat(p), y: r.midY)
            }
            context.stroke(seamLine, with: .color(Color.white.opacity(0.75 * fadeOut)), lineWidth: 1.4)

            let sparkRadius: CGFloat = 14.0
            let sparkRect = CGRect(
                x: sparkCenter.x - sparkRadius,
                y: sparkCenter.y - sparkRadius,
                width: sparkRadius * 2,
                height: sparkRadius * 2
            )
            let sparkGrad = Gradient(colors: [
                Color.white.opacity(0.95 * fadeOut),
                accent.opacity(0.55 * fadeOut),
                accent.opacity(0.0),
            ])
            context.fill(
                Path(ellipseIn: sparkRect),
                with: .radialGradient(sparkGrad, center: sparkCenter, startRadius: 0, endRadius: sparkRadius)
            )
        }

        // 2. Subtle full-frame unification sweep across the stitched image
        let sweepX = fittedRect.minX + fittedRect.width * CGFloat(p)
        let sweepWidth = max(24.0, fittedRect.width * 0.14)
        let sweepRect = CGRect(
            x: sweepX - sweepWidth * 0.5,
            y: fittedRect.minY,
            width: sweepWidth,
            height: fittedRect.height
        ).intersection(fittedRect)
        if !sweepRect.isEmpty {
            let sweepGrad = Gradient(colors: [
                Color.white.opacity(0.0),
                accent.opacity(0.18 * fadeOut),
                Color.white.opacity(0.28 * fadeOut),
                Color.white.opacity(0.0),
            ])
            context.fill(
                Path(sweepRect),
                with: .linearGradient(
                    sweepGrad,
                    startPoint: CGPoint(x: sweepRect.minX, y: sweepRect.midY),
                    endPoint: CGPoint(x: sweepRect.maxX, y: sweepRect.midY)
                )
            )
        }
    }
}

// MARK: - Unified Preview Input Descriptor

/// Describes the current content displayed in the single unified preview window.
enum UnifiedPreviewContent {
    case empty
    case image(before: PlatformImage, after: PlatformImage?, scaleLabel: String?)
    case video(
        beforeURL: URL,
        beforeThumbnail: PlatformImage?,
        afterURL: URL?,
        afterThumbnail: PlatformImage?,
        contentSize: CGSize,
        duration: Double,
        hasAudio: Bool,
        scaleLabel: String?
    )
}

// MARK: - Unified Preview Stage

/// Single unified preview window for:
/// 1. Empty viewfinder import state
/// 2. Original image / video (with zoom, pan, and Play/Pause/Stop)
/// 3. Live processing preview (progressive tiles, mosaic shimmer, video frame preview, tile stitching animation)
/// 4. Before / After split comparison for BOTH images AND synchronized playing/paused videos at any zoom level.
struct UnifiedPreviewStage: View {
    let content: UnifiedPreviewContent
    let isProcessing: Bool
    let livePreview: SRLivePreview?
    let progress: SRJobProgress?
    let processingFallbackText: String?

    @Binding var pickerItem: PhotosPickerItem?
    let onImportFiles: () -> Void
    let onClearMedia: () -> Void
    let onCancelProcessing: () -> Void

    @StateObject private var videoController = SyncedVideoController()

    @State private var splitRatio: CGFloat = 0.5
    @State private var zoomScale: CGFloat = 1.0
    @State private var lastZoomScale: CGFloat = 1.0
    @State private var panOffset: CGSize = .zero
    @State private var lastPanOffset: CGSize = .zero
    @State private var isDraggingSplit = false
    @State private var wasPlayingBeforeScrub = false

    private let bgColor = Color(red: 0.05, green: 0.05, blue: 0.06)
    private let surface = Color(red: 0.09, green: 0.09, blue: 0.10)
    private let surfaceElevated = Color(red: 0.13, green: 0.13, blue: 0.15)
    private let hairline = Color.white.opacity(0.09)
    private let accent = Color(red: 1.0, green: 0.62, blue: 0.04)

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                switch content {
                case .empty:
                    emptyImportStage
                default:
                    activeMediaStage
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .stroke(hairline, lineWidth: 0.75)
            )

            // Video transport bar (Play / Pause / Stop / Scrubber) for original & enhanced videos
            if case .video(_, _, _, _, _, _, let hasAudio, _) = content, !isProcessing {
                videoTransportBar(hasAudio: hasAudio)
                    .padding(.top, 8)
            }
        }
        .onAppear { syncVideoController() }
        .onChange(of: videoSyncKey) { _, _ in syncVideoController() }
        .onChange(of: isProcessing) { _, processing in
            if processing {
                videoController.pause()
            } else {
                syncVideoController()
            }
        }
        .onDisappear { videoController.teardown() }
    }

    private var videoSyncKey: String {
        switch content {
        case .video(let bURL, _, let aURL, _, _, _, _, _):
            return "\(bURL.path)|\(aURL?.path ?? "")"
        default:
            return "none"
        }
    }

    private func syncVideoController() {
        switch content {
        case .video(let bURL, _, let aURL, _, _, let dur, _, _):
            if !isProcessing {
                videoController.configure(beforeURL: bURL, afterURL: aURL, knownDuration: dur)
            }
        default:
            videoController.teardown()
        }
    }

    private var hasEnhancedComparison: Bool {
        if isProcessing { return false }
        switch content {
        case .image(_, let after, _): return after != nil
        case .video(_, _, let afterURL, _, _, _, _, _): return afterURL != nil
        case .empty: return false
        }
    }

    private var scaleBadgeLabel: String? {
        switch content {
        case .image(_, _, let label): return label
        case .video(_, _, _, _, _, _, _, let label): return label
        case .empty: return nil
        }
    }

    private var currentContentSize: CGSize {
        if isProcessing, let lp = livePreview, lp.contentSize.width > 0, lp.contentSize.height > 0 {
            return lp.contentSize
        }
        switch content {
        case .image(let before, let after, _):
            let img = after ?? before
            return img.pixelSize
        case .video(_, _, _, _, let size, _, _, _):
            return size.width > 0 && size.height > 0 ? size : CGSize(width: 16, height: 9)
        case .empty:
            return CGSize(width: 16, height: 9)
        }
    }

    // MARK: - Active Media Stage (Image + Video + Live Processing + Compare)

    private var activeMediaStage: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let splitX = max(20, min(w - 20, w * splitRatio))
            let fitRect = Self.fittedRect(contentSize: currentContentSize, in: geo.size)

            ZStack {
                bgColor

                // 1. Main visual layers (underneath = After/Progressive or Original; top masked = Before)
                if isProcessing {
                    processingMediaLayer(viewportSize: geo.size, fitRect: fitRect)
                } else if hasEnhancedComparison {
                    // Underneath: Enhanced (right side of split)
                    afterMediaLayer(viewportSize: geo.size)
                        .scaleEffect(zoomScale)
                        .offset(panOffset)

                    // On top, masked to left of splitX: Original (left side of split)
                    beforeMediaLayer(viewportSize: geo.size)
                        .scaleEffect(zoomScale)
                        .offset(panOffset)
                        .mask(
                            HStack(spacing: 0) {
                                Rectangle().frame(width: splitX)
                                Spacer(minLength: 0)
                            }
                        )
                } else {
                    // Original-only preview (image or playable video)
                    beforeMediaLayer(viewportSize: geo.size)
                        .scaleEffect(zoomScale)
                        .offset(panOffset)
                }

                // 2. Subtle viewfinder corner reticle when not comparing
                if !hasEnhancedComparison && !isProcessing {
                    ViewfinderCorners()
                        .padding(10)
                        .allowsHitTesting(false)
                }

                // 3. Before / After vertical split divider & optical dial handle
                if hasEnhancedComparison {
                    splitDividerOverlay(width: w, height: h, splitX: splitX)
                }

                // 4. Top status tags & controls (Original / Enhanced / Zoom / Clear)
                topOverlayBar

                // 5. Bottom live processing HUD (non-intrusive translucent bar)
                if isProcessing {
                    VStack {
                        Spacer()
                        liveProcessingHUD
                            .padding(.horizontal, 12)
                            .padding(.bottom, 12)
                    }
                }
            }
            .contentShape(Rectangle())
            // Double-tap to toggle 1× <-> 2.5× zoom
            .onTapGesture(count: 2) {
                withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) {
                    if zoomScale > 1.05 {
                        resetZoom()
                    } else {
                        zoomScale = 2.5
                        lastZoomScale = 2.5
                        panOffset = .zero
                        lastPanOffset = .zero
                    }
                }
            }
            // Pinch-to-zoom (1× .. 8×)
            .simultaneousGesture(
                MagnifyGesture()
                    .onChanged { value in
                        let proposed = lastZoomScale * value.magnification
                        let clamped = max(1.0, min(8.0, proposed))
                        zoomScale = clamped
                        panOffset = clampOffset(panOffset, scale: clamped, size: geo.size)
                    }
                    .onEnded { _ in
                        lastZoomScale = zoomScale
                        if zoomScale <= 1.02 {
                            withAnimation(.easeOut(duration: 0.18)) {
                                resetZoom()
                            }
                        } else {
                            lastPanOffset = panOffset
                        }
                    }
            )
            // Drag: pan when zoomed in, or move split slider when at 1× and comparing
            .gesture(
                DragGesture(minimumDistance: 2)
                    .onChanged { value in
                        if isDraggingSplit { return }
                        if zoomScale > 1.02 {
                            let next = CGSize(
                                width: lastPanOffset.width + value.translation.width,
                                height: lastPanOffset.height + value.translation.height
                            )
                            panOffset = clampOffset(next, scale: zoomScale, size: geo.size)
                        } else if hasEnhancedComparison {
                            splitRatio = max(0.03, min(0.97, value.location.x / max(1, w)))
                        }
                    }
                    .onEnded { _ in
                        lastPanOffset = panOffset
                    }
            )
            .environment(\.layoutDirection, .leftToRight)
        }
    }

    @ViewBuilder
    private func beforeMediaLayer(viewportSize: CGSize) -> some View {
        switch content {
        case .image(let before, _, _):
            Image(platformImage: before)
                .resizable()
                .scaledToFit()
                .frame(width: viewportSize.width, height: viewportSize.height)
        case .video(_, let thumb, _, _, _, _, _, _):
            if let player = videoController.beforePlayer {
                VideoLayerView(player: player)
                    .frame(width: viewportSize.width, height: viewportSize.height)
            } else if let thumb {
                Image(platformImage: thumb)
                    .resizable()
                    .scaledToFit()
                    .frame(width: viewportSize.width, height: viewportSize.height)
            }
        case .empty:
            EmptyView()
        }
    }

    @ViewBuilder
    private func afterMediaLayer(viewportSize: CGSize) -> some View {
        switch content {
        case .image(_, let after, _):
            if let after {
                Image(platformImage: after)
                    .resizable()
                    .scaledToFit()
                    .frame(width: viewportSize.width, height: viewportSize.height)
            }
        case .video(_, _, _, let afterThumb, _, _, _, _):
            if let player = videoController.afterPlayer {
                VideoLayerView(player: player)
                    .frame(width: viewportSize.width, height: viewportSize.height)
            } else if let afterThumb {
                Image(platformImage: afterThumb)
                    .resizable()
                    .scaledToFit()
                    .frame(width: viewportSize.width, height: viewportSize.height)
            }
        case .empty:
            EmptyView()
        }
    }

    @ViewBuilder
    private func processingMediaLayer(viewportSize: CGSize, fitRect: CGRect) -> some View {
        let displayedImg: PlatformImage? = {
            if let lp = livePreview {
                return lp.progressiveImage ?? lp.baseImage
            }
            switch content {
            case .image(let before, _, _): return before
            case .video(_, let thumb, _, _, _, _, _, _): return thumb
            case .empty: return nil
            }
        }()

        ZStack {
            if let img = displayedImg {
                if let lp = livePreview,
                   lp.stitchPhase == .processingTiles,
                   lp.tiles.count > 1,
                   !lp.activeTileIndices.isEmpty {
                    // 1. Outside unprocessed region: dimmed & blurred
                    Image(platformImage: img)
                        .resizable()
                        .scaledToFit()
                        .frame(width: viewportSize.width, height: viewportSize.height)
                        .blur(radius: 10)
                        .overlay(Color.black.opacity(0.55))
                        .clipped()

                    // 2. Already completed tiles: sharp enhanced pixels clearly visible
                    if !lp.completedTileIndices.isEmpty {
                        Image(platformImage: img)
                            .resizable()
                            .scaledToFit()
                            .frame(width: viewportSize.width, height: viewportSize.height)
                            .overlay(Color.black.opacity(0.12))
                            .mask(
                                TileRegionMask(
                                    tiles: lp.tiles.filter { lp.completedTileIndices.contains($0.id) },
                                    fittedRect: fitRect
                                )
                            )
                    }

                    // 3. Currently processing tile(s): bright & unblurred spotlight under mosaic shimmer
                    Image(platformImage: img)
                        .resizable()
                        .scaledToFit()
                        .frame(width: viewportSize.width, height: viewportSize.height)
                        .mask(
                            TileRegionMask(
                                tiles: lp.tiles.filter { lp.activeTileIndices.contains($0.id) },
                                fittedRect: fitRect
                            )
                        )
                } else {
                    Image(platformImage: img)
                        .resizable()
                        .scaledToFit()
                        .frame(width: viewportSize.width, height: viewportSize.height)
                }
            }

            if let lp = livePreview {
                LiveProcessingOverlay(preview: lp, fittedRect: fitRect)
                    .frame(width: viewportSize.width, height: viewportSize.height)
            }
        }
        .scaleEffect(zoomScale)
        .offset(panOffset)
    }

    // MARK: - Split Divider & Optical Handle

    private func splitDividerOverlay(width: CGFloat, height: CGFloat, splitX: CGFloat) -> some View {
        ZStack {
            // Hairline vertical divider
            Rectangle()
                .fill(accent)
                .frame(width: 1.5, height: height)
                .shadow(color: .black.opacity(0.65), radius: 2, x: 0, y: 0)
                .position(x: splitX, y: height / 2)
                .allowsHitTesting(false)

            // Optical dial handle
            Circle()
                .fill(Color(red: 0.08, green: 0.08, blue: 0.09))
                .frame(width: 34, height: 34)
                .overlay(Circle().stroke(accent, lineWidth: 1.5))
                .shadow(color: .black.opacity(0.65), radius: 8, x: 0, y: 2)
                .overlay(
                    HStack(spacing: 3) {
                        Image(systemName: "chevron.left")
                            .font(.system(size: 8, weight: .bold))
                        Image(systemName: "chevron.right")
                            .font(.system(size: 8, weight: .bold))
                    }
                    .foregroundStyle(accent)
                )
                .position(x: splitX, y: height / 2)
                .allowsHitTesting(false)

            // Dedicated 44pt-wide hit strip so dragging the split works smoothly even when zoomed in!
            Color.clear
                .frame(width: 44, height: height)
                .contentShape(Rectangle())
                .position(x: splitX, y: height / 2)
                .highPriorityGesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            isDraggingSplit = true
                            splitRatio = max(0.03, min(0.97, value.location.x / max(1, width)))
                        }
                        .onEnded { _ in
                            isDraggingSplit = false
                        }
                )
        }
    }

    // MARK: - Top Overlay Bar (Compare Tags, Live Status, Zoom Reset, Clear)

    private var topOverlayBar: some View {
        VStack {
            HStack(spacing: 8) {
                if hasEnhancedComparison {
                    stageTag(L10n.tr("compare.original"), highlighted: false)
                } else if isProcessing {
                    liveStatusPill
                }

                Spacer()

                if zoomScale > 1.04 {
                    Button {
                        withAnimation(.spring(response: 0.25, dampingFraction: 0.85)) {
                            resetZoom()
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Text(String(format: "%.1f×", zoomScale))
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            Image(systemName: "arrow.counterclockwise")
                                .font(.system(size: 10, weight: .bold))
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(Color.black.opacity(0.75), in: Capsule())
                        .overlay(Capsule().stroke(accent.opacity(0.55), lineWidth: 0.7))
                    }
                }

                if hasEnhancedComparison, let label = scaleBadgeLabel {
                    stageTag(L10n.tr("compare.enhanced", label), highlighted: true)
                }

                if !isProcessing {
                    Button {
                        videoController.teardown()
                        resetZoom()
                        onClearMedia()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundStyle(.white)
                            .frame(width: 28, height: 28)
                            .background(Color.black.opacity(0.72), in: Circle())
                            .overlay(Circle().stroke(Color.white.opacity(0.22), lineWidth: 0.6))
                    }
                }
            }
            .padding(12)
            Spacer()
        }
    }

    @ViewBuilder
    private var liveStatusPill: some View {
        if let lp = livePreview {
            let pillText: String = {
                if case .stitching = lp.stitchPhase {
                    return L10n.tr("processing.stitching_tiles")
                }
                if lp.mediaKind == .video, let cur = lp.currentFrameIndex, let tot = lp.totalFrames {
                    return L10n.tr("processing.frame_badge", cur, tot)
                }
                if lp.tiles.count > 1 {
                    let done = lp.completedTileIndices.count
                    return L10n.tr("processing.tile_badge", done, lp.tiles.count)
                }
                return L10n.tr("processing.live_badge")
            }()

            HStack(spacing: 6) {
                Circle()
                    .fill(accent)
                    .frame(width: 6, height: 6)
                Text(pillText)
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.white)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Color.black.opacity(0.76), in: Capsule())
            .overlay(Capsule().stroke(accent.opacity(0.55), lineWidth: 0.7))
        }
    }

    private func stageTag(_ text: String, highlighted: Bool) -> some View {
        Text(text)
            .font(.system(size: 11, weight: .semibold, design: .monospaced))
            .foregroundStyle(highlighted ? accent : .white.opacity(0.9))
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(Color.black.opacity(0.72), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .stroke(highlighted ? accent.opacity(0.5) : Color.white.opacity(0.18), lineWidth: 0.6)
            )
    }

    // MARK: - Non-Intrusive Live Processing HUD

    private var liveProcessingHUD: some View {
        VStack(spacing: 8) {
            if let prog = progress {
                HStack(spacing: 8) {
                    Text(prog.stage)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.white)
                        .lineLimit(1)
                    Spacer()
                    Text(String(format: "%.0f%%", prog.fraction * 100))
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(accent)
                }

                ProgressView(value: prog.fraction)
                    .progressViewStyle(.linear)
                    .tint(accent)

                HStack {
                    Text(L10n.tr("processing.elapsed", prog.elapsedSeconds))
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.55))
                    Spacer()
                    Button(L10n.tr("common.cancel")) {
                        onCancelProcessing()
                    }
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.85))
                }
            } else {
                HStack(spacing: 10) {
                    ProgressView()
                        .tint(accent)
                        .scaleEffect(0.85)
                    Text(processingFallbackText ?? L10n.tr("processing.default"))
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.white)
                    Spacer()
                    Button(L10n.tr("common.cancel")) {
                        onCancelProcessing()
                    }
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.85))
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .background(Color.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(Color.white.opacity(0.14), lineWidth: 0.7)
        )
    }

    // MARK: - Video Transport Controls (Play / Pause / Stop / Scrubber / Mute)

    private func videoTransportBar(hasAudio: Bool) -> some View {
        HStack(spacing: 10) {
            // Play / Pause
            Button {
                videoController.togglePlayPause()
            } label: {
                Image(systemName: videoController.isPlaying ? "pause.fill" : "play.fill")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.black)
                    .frame(width: 30, height: 30)
                    .background(accent, in: Circle())
            }

            // Stop (pause + rewind to 0:00)
            Button {
                videoController.stop()
            } label: {
                Image(systemName: "stop.fill")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.88))
                    .frame(width: 28, height: 28)
                    .background(surfaceElevated, in: Circle())
                    .overlay(Circle().stroke(hairline, lineWidth: 0.6))
            }

            // Scrubber slider
            Slider(
                value: Binding(
                    get: { min(max(0, videoController.currentTime), max(0.01, videoController.duration)) },
                    set: { videoController.scrub(to: $0) }
                ),
                in: 0...max(0.01, videoController.duration),
                onEditingChanged: { editing in
                    if editing {
                        wasPlayingBeforeScrub = videoController.isPlaying
                        videoController.beginScrubbing()
                    } else {
                        videoController.endScrubbing(resume: wasPlayingBeforeScrub)
                    }
                }
            )
            .tint(accent)

            // Timecode readout
            Text("\(Self.formatTime(videoController.currentTime)) / \(Self.formatTime(videoController.duration))")
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundStyle(.white.opacity(0.68))
                .fixedSize()

            if hasAudio {
                Button {
                    videoController.isMuted.toggle()
                } label: {
                    Image(systemName: videoController.isMuted ? "speaker.slash.fill" : "speaker.wave.2.fill")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.white.opacity(0.8))
                        .frame(width: 26, height: 26)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(surface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(hairline, lineWidth: 0.6)
        )
        .environment(\.layoutDirection, .leftToRight)
    }

    // MARK: - Empty Import Viewfinder State

    private var emptyImportStage: some View {
        ZStack {
            surface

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

            ViewfinderCorners()
                .padding(16)
                .allowsHitTesting(false)

            VStack(spacing: 22) {
                ZStack {
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(surfaceElevated)
                        .frame(width: 64, height: 64)
                        .overlay(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .stroke(Color.white.opacity(0.12), lineWidth: 0.75)
                        )
                    Image(systemName: "viewfinder")
                        .font(.system(size: 28, weight: .light))
                        .foregroundStyle(accent)
                }

                VStack(spacing: 6) {
                    Text(L10n.tr("home.hero.title"))
                        .font(.system(size: 22, weight: .semibold))
                        .foregroundStyle(.white)
                    Text(L10n.tr("home.hero.subtitle"))
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.55))
                        .multilineTextAlignment(.center)
                }

                HStack(spacing: 10) {
                    PhotosPicker(selection: $pickerItem, matching: .any(of: [.images, .videos])) {
                        Label(L10n.tr("home.import.photos"), systemImage: "photo")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 13)
                            .background(Color.white, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            .foregroundStyle(.black)
                    }

                    Button {
                        onImportFiles()
                    } label: {
                        Label(L10n.tr("home.import.files"), systemImage: "folder")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 13)
                            .background(surfaceElevated, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .stroke(Color.white.opacity(0.12), lineWidth: 0.75)
                            )
                            .foregroundStyle(.white)
                    }
                }
                .padding(.horizontal, 24)
            }
            .padding(.vertical, 32)
        }
    }

    // MARK: - Geometry & Formatting Helpers

    private func resetZoom() {
        zoomScale = 1.0
        lastZoomScale = 1.0
        panOffset = .zero
        lastPanOffset = .zero
    }

    private func clampOffset(_ offset: CGSize, scale: CGFloat, size: CGSize) -> CGSize {
        let maxX = max(0, (size.width * (scale - 1.0)) * 0.5)
        let maxY = max(0, (size.height * (scale - 1.0)) * 0.5)
        return CGSize(
            width: max(-maxX, min(maxX, offset.width)),
            height: max(-maxY, min(maxY, offset.height))
        )
    }

    static func fittedRect(contentSize: CGSize, in containerSize: CGSize) -> CGRect {
        guard contentSize.width > 0, contentSize.height > 0,
              containerSize.width > 0, containerSize.height > 0 else {
            return CGRect(origin: .zero, size: containerSize)
        }
        let s = min(containerSize.width / contentSize.width,
                    containerSize.height / contentSize.height)
        let w = contentSize.width * s
        let h = contentSize.height * s
        return CGRect(
            x: (containerSize.width - w) * 0.5,
            y: (containerSize.height - h) * 0.5,
            width: w,
            height: h
        )
    }

    private static func formatTime(_ sec: Double) -> String {
        guard sec.isFinite && sec >= 0 else { return "0:00" }
        let total = Int(sec.rounded(.down))
        let m = total / 60
        let s = total % 60
        return String(format: "%d:%02d", m, s)
    }
}

/// Mask shape covering a subset of normalized tile rects inside the fitted media rect.
private struct TileRegionMask: Shape {
    let tiles: [SRTileRect]
    let fittedRect: CGRect

    func path(in rect: CGRect) -> Path {
        var path = Path()
        guard fittedRect.width > 0, fittedRect.height > 0 else { return path }
        for tile in tiles {
            let nr = tile.normalizedRect
            let r = CGRect(
                x: fittedRect.minX + nr.minX * fittedRect.width,
                y: fittedRect.minY + nr.minY * fittedRect.height,
                width: nr.width * fittedRect.width,
                height: nr.height * fittedRect.height
            )
            path.addRect(r)
        }
        return path
    }
}

/// Precision corner bracket reticle drawn inside the viewfinder stage.
private struct ViewfinderCorners: View {
    var length: CGFloat = 14
    var thickness: CGFloat = 1.25
    var color: Color = .white.opacity(0.35)

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            Path { p in
                p.move(to: CGPoint(x: 0, y: length))
                p.addLine(to: CGPoint(x: 0, y: 0))
                p.addLine(to: CGPoint(x: length, y: 0))

                p.move(to: CGPoint(x: w - length, y: 0))
                p.addLine(to: CGPoint(x: w, y: 0))
                p.addLine(to: CGPoint(x: w, y: length))

                p.move(to: CGPoint(x: 0, y: h - length))
                p.addLine(to: CGPoint(x: 0, y: h))
                p.addLine(to: CGPoint(x: length, y: h))

                p.move(to: CGPoint(x: w - length, y: h))
                p.addLine(to: CGPoint(x: w, y: h))
                p.addLine(to: CGPoint(x: w, y: h - length))
            }
            .stroke(color, lineWidth: thickness)
        }
    }
}
