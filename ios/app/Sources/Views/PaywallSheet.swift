import SwiftUI

struct PaywallSheet: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var storeManager: StoreManager
    @EnvironmentObject private var languageManager: LanguageManager

    private let bg = Color(red: 0.04, green: 0.04, blue: 0.05)
    private let surface = Color(red: 0.09, green: 0.09, blue: 0.10)
    private let surfaceElevated = Color(red: 0.13, green: 0.13, blue: 0.15)
    private let hairline = Color.white.opacity(0.09)
    private let accent = Color(red: 1.0, green: 0.62, blue: 0.04)

    var body: some View {
        NavigationStack {
            ZStack {
                bg.ignoresSafeArea()

                ScrollView {
                    VStack(spacing: 20) {
                        heroSection
                        featureCard
                        pricingCard
                    }
                    .padding(.horizontal, 20)
                    .padding(.top, 8)
                    .padding(.bottom, 28)
                }
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button {
                        dismiss()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.8))
                            .frame(width: 30, height: 30)
                            .background(surfaceElevated, in: Circle())
                    }
                }
            }
            .onChange(of: storeManager.isProUnlocked) { _, unlocked in
                if unlocked {
                    dismiss()
                }
            }
            .task {
                if storeManager.product == nil {
                    await storeManager.loadProduct()
                }
            }
            .alert(L10n.tr("common.alert.title"), isPresented: Binding(
                get: { storeManager.errorMessage != nil },
                set: { if !$0 { storeManager.errorMessage = nil } }
            )) {
                Button(L10n.tr("common.ok"), role: .cancel) {}
            } message: {
                Text(storeManager.errorMessage ?? "")
            }
        }
        .environment(\.locale, languageManager.locale)
        .environment(\.layoutDirection, languageManager.layoutDirection)
        .preferredColorScheme(.dark)
    }

    private var heroSection: some View {
        VStack(spacing: 12) {
            ZStack {
                Circle()
                    .fill(accent.opacity(0.16))
                    .frame(width: 76, height: 76)
                Circle()
                    .stroke(accent.opacity(0.45), lineWidth: 1)
                    .frame(width: 76, height: 76)
                Image(systemName: "sparkles")
                    .font(.system(size: 30, weight: .semibold))
                    .foregroundStyle(accent)
            }

            HStack(spacing: 6) {
                Text(L10n.tr("app.name"))
                    .font(.system(size: 24, weight: .bold))
                    .foregroundStyle(.white)
                Text("PRO")
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .tracking(1.4)
                    .foregroundStyle(.black)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(accent, in: Capsule())
            }

            Text(L10n.tr("iap.paywall.title"))
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(.white)
                .multilineTextAlignment(.center)

            Text(L10n.tr("iap.paywall.subtitle"))
                .font(.subheadline)
                .foregroundStyle(.white.opacity(0.65))
                .multilineTextAlignment(.center)
        }
        .padding(.top, 4)
    }

    private var featureCard: some View {
        VStack(spacing: 0) {
            featureRow(
                icon: "checkmark.circle.fill",
                iconColor: .white.opacity(0.55),
                title: L10n.tr("iap.feature.x1.title"),
                subtitle: L10n.tr("iap.feature.x1.subtitle"),
                badge: L10n.tr("iap.badge.free"),
                badgeHighlighted: false
            )
            Divider().background(hairline)
            featureRow(
                icon: "arrow.up.left.and.arrow.down.right",
                iconColor: accent,
                title: L10n.tr("iap.feature.x2.title"),
                subtitle: L10n.tr("iap.feature.x2.subtitle"),
                badge: "PRO",
                badgeHighlighted: true
            )
            Divider().background(hairline)
            featureRow(
                icon: "4k.tv.fill",
                iconColor: accent,
                title: L10n.tr("iap.feature.x4.title"),
                subtitle: L10n.tr("iap.feature.x4.subtitle"),
                badge: "PRO",
                badgeHighlighted: true
            )
            Divider().background(hairline)
            featureRow(
                icon: "infinity",
                iconColor: accent,
                title: L10n.tr("iap.feature.lifetime.title"),
                subtitle: L10n.tr("iap.feature.lifetime.subtitle"),
                badge: "PRO",
                badgeHighlighted: true
            )
        }
        .background(surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(hairline, lineWidth: 0.75)
        )
    }

    private func featureRow(
        icon: String,
        iconColor: Color,
        title: String,
        subtitle: String,
        badge: String,
        badgeHighlighted: Bool
    ) -> some View {
        HStack(spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(iconColor)
                .frame(width: 28)

            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.white)
                Text(subtitle)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.58))
            }

            Spacer()

            Text(badge)
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(badgeHighlighted ? .black : .white.opacity(0.75))
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(
                    badgeHighlighted ? accent : Color.white.opacity(0.12),
                    in: Capsule()
                )
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 13)
    }

    private var pricingCard: some View {
        VStack(spacing: 14) {
            VStack(spacing: 4) {
                Text(storeManager.displayPrice)
                    .font(.system(size: 34, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white)
                Text(L10n.tr("iap.paywall.one_time_note"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(accent)
            }

            Button {
                Task { await storeManager.purchasePro() }
            } label: {
                HStack(spacing: 8) {
                    if storeManager.isPurchasing {
                        ProgressView()
                            .tint(.black)
                    } else {
                        Image(systemName: "lock.open.fill")
                            .font(.system(size: 14, weight: .semibold))
                        Text(L10n.tr("iap.paywall.buy_button", storeManager.displayPrice))
                            .font(.system(size: 16, weight: .semibold))
                    }
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 15)
                .background(accent, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .foregroundStyle(.black)
            }
            .disabled(storeManager.isPurchasing || storeManager.isRestoring)

            Button {
                Task { await storeManager.restorePurchases() }
            } label: {
                if storeManager.isRestoring {
                    ProgressView()
                        .tint(.white.opacity(0.8))
                } else {
                    Text(L10n.tr("iap.action.restore"))
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(.white.opacity(0.75))
                }
            }
            .padding(.top, 2)
            .disabled(storeManager.isPurchasing || storeManager.isRestoring)

            if let statusMessage = storeManager.statusMessage {
                Text(statusMessage)
                    .font(.caption)
                    .foregroundStyle(accent)
                    .multilineTextAlignment(.center)
            }

            Text(L10n.tr("iap.paywall.fine_print"))
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.42))
                .multilineTextAlignment(.center)
        }
        .padding(18)
        .background(surface, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(accent.opacity(0.28), lineWidth: 0.9)
        )
    }
}
