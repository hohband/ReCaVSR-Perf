import SwiftUI

/// Optical darkroom before/after split viewer with hairline reticle divider.
struct BeforeAfterSlider: View {
    @EnvironmentObject private var languageManager: LanguageManager

    let beforeImage: PlatformImage
    let afterImage: PlatformImage
    let scaleLabel: String

    @State private var splitRatio: CGFloat = 0.5

    private let accent = Color(red: 1.0, green: 0.62, blue: 0.04)

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let splitX = max(20, min(w - 20, w * splitRatio))

            ZStack {
                Color(red: 0.05, green: 0.05, blue: 0.06)

                // Full enhanced image (underneath)
                Image(platformImage: afterImage)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)

                // Clipped original image (left side)
                Image(platformImage: beforeImage)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)
                    .mask(
                        HStack(spacing: 0) {
                            Rectangle().frame(width: splitX)
                            Spacer(minLength: 0)
                        }
                    )

                // Corner viewfinder tags
                VStack {
                    HStack {
                        tag(L10n.tr("compare.original"), highlighted: false)
                        Spacer()
                        tag(L10n.tr("compare.enhanced", scaleLabel), highlighted: true)
                    }
                    .padding(12)
                    Spacer()
                }

                // Hairline divider
                Rectangle()
                    .fill(accent)
                    .frame(width: 1.5, height: h)
                    .shadow(color: .black.opacity(0.6), radius: 2, x: 0, y: 0)
                    .position(x: splitX, y: h / 2)

                // Optical dial handle
                Circle()
                    .fill(Color(red: 0.08, green: 0.08, blue: 0.09))
                    .frame(width: 34, height: 34)
                    .overlay(
                        Circle()
                            .stroke(accent, lineWidth: 1.5)
                    )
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
                    .position(x: splitX, y: h / 2)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        splitRatio = max(0.03, min(0.97, value.location.x / max(1, w)))
                    }
            )
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .stroke(Color.white.opacity(0.10), lineWidth: 0.75)
            )
            .environment(\.layoutDirection, .leftToRight)
        }
    }

    private func tag(_ text: String, highlighted: Bool) -> some View {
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
}
