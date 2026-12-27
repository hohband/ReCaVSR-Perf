import SwiftUI

/// Interactive before/after comparison slider for inspecting super-resolution sharpness.
struct BeforeAfterSlider: View {
    let beforeImage: UIImage
    let afterImage: UIImage
    let scaleLabel: String

    @State private var splitRatio: CGFloat = 0.5

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let splitX = max(16, min(w - 16, w * splitRatio))

            ZStack {
                // Full "After" image (underneath)
                Image(uiImage: afterImage)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)

                // Clipped "Before" image (left side)
                Image(uiImage: beforeImage)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)
                    .mask(
                        HStack(spacing: 0) {
                            Rectangle().frame(width: splitX)
                            Spacer(minLength: 0)
                        }
                    )

                // Subtle corner labels
                VStack {
                    HStack {
                        badge("原图")
                        Spacer()
                        badge("超分 \(scaleLabel)")
                    }
                    .padding(12)
                    Spacer()
                }

                // Vertical divider line + draggable knob
                Rectangle()
                    .fill(.white.opacity(0.95))
                    .frame(width: 2, height: h)
                    .shadow(color: .black.opacity(0.45), radius: 2, x: 0, y: 0)
                    .position(x: splitX, y: h / 2)

                Circle()
                    .fill(.white)
                    .frame(width: 36, height: 36)
                    .shadow(color: .black.opacity(0.35), radius: 6, x: 0, y: 2)
                    .overlay(
                        Image(systemName: "arrow.left.and.right")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundStyle(.black.opacity(0.85))
                    )
                    .position(x: splitX, y: h / 2)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        splitRatio = max(0.02, min(0.98, value.location.x / max(1, w)))
                    }
            )
            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
            .background(
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .fill(Color.black.opacity(0.88))
            )
        }
    }

    private func badge(_ text: String) -> some View {
        Text(text)
            .font(.caption.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(.black.opacity(0.55), in: Capsule())
            .overlay(Capsule().stroke(.white.opacity(0.2), lineWidth: 0.5))
    }
}
