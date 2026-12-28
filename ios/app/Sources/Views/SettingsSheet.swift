import SwiftUI

struct SettingsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var modelManager: ModelManager
    @EnvironmentObject private var languageManager: LanguageManager
    @EnvironmentObject private var storeManager: StoreManager

    @Binding var colorFix: SRColorFix
    @State private var showFileImporter = false
    @State private var showPaywall = false

    private let accent = Color(red: 1.0, green: 0.62, blue: 0.04)

    var body: some View {
        NavigationStack {
            Form {
                Section(L10n.tr("iap.settings.section")) {
                    if storeManager.isProUnlocked {
                        HStack(spacing: 12) {
                            Image(systemName: "checkmark.seal.fill")
                                .font(.title3)
                                .foregroundStyle(accent)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(L10n.tr("iap.settings.unlocked.title"))
                                    .font(.subheadline.weight(.semibold))
                                Text(L10n.tr("iap.settings.unlocked.subtitle"))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                    } else {
                        Button {
                            showPaywall = true
                        } label: {
                            HStack(spacing: 12) {
                                Image(systemName: "sparkles")
                                    .font(.title3)
                                    .foregroundStyle(accent)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(L10n.tr("iap.settings.upgrade.title"))
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(.primary)
                                    Text(L10n.tr("iap.settings.upgrade.subtitle"))
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Text(storeManager.displayPrice)
                                    .font(.system(size: 13, weight: .bold, design: .monospaced))
                                    .foregroundStyle(.black)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .background(accent, in: Capsule())
                            }
                        }

                        Button {
                            Task { await storeManager.restorePurchases() }
                        } label: {
                            HStack {
                                Text(L10n.tr("iap.action.restore"))
                                    .foregroundStyle(accent)
                                Spacer()
                                if storeManager.isRestoring {
                                    ProgressView()
                                        .tint(accent)
                                }
                            }
                        }
                        .disabled(storeManager.isRestoring)

                        if let statusMessage = storeManager.statusMessage {
                            Text(statusMessage)
                                .font(.caption)
                                .foregroundStyle(accent)
                        }
                    }
                }

                Section(L10n.tr("settings.section.offline_model")) {
                    switch modelManager.state {
                    case .missing:
                        HStack(spacing: 12) {
                            Image(systemName: "externaldrive.badge.plus")
                                .font(.title3)
                                .foregroundStyle(accent)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(L10n.tr("settings.model.missing.title"))
                                    .font(.subheadline.weight(.semibold))
                                Text(L10n.tr("settings.model.missing.subtitle"))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Button(L10n.tr("settings.model.import_from_files")) {
                            showFileImporter = true
                        }
                        .foregroundStyle(accent)
                    case .verifying:
                        HStack(spacing: 10) {
                            ProgressView()
                                .tint(accent)
                            Text(L10n.tr("settings.model.verifying"))
                        }
                    case .downloading(let p):
                        ProgressView(value: p)
                            .tint(accent)
                    case .ready(let bytes):
                        let gib = Double(bytes) / (1024 * 1024 * 1024)
                        HStack(spacing: 12) {
                            Image(systemName: "checkmark.circle.fill")
                                .font(.title3)
                                .foregroundStyle(accent)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(L10n.tr("settings.model.ready.title"))
                                    .font(.subheadline.weight(.semibold))
                                Text(L10n.tr("settings.model.ready.subtitle", gib))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        if !modelManager.isBundled {
                            Button(L10n.tr("settings.model.remove"), role: .destructive) {
                                modelManager.deletePackage()
                            }
                        }
                    case .failed(let msg):
                        Label(msg, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                            .font(.caption)
                        Button(L10n.tr("settings.model.reimport")) {
                            showFileImporter = true
                        }
                        .foregroundStyle(accent)
                    }
                }

                Section(L10n.tr("settings.section.style")) {
                    Picker(L10n.tr("home.controls.color_style"), selection: $colorFix) {
                        ForEach(SRColorFix.allCases) { c in
                            Text(c.label).tag(c)
                        }
                    }
                    .tint(accent)
                }

                Section(L10n.tr("settings.section.language")) {
                    Picker(L10n.tr("settings.language.picker"), selection: $languageManager.selectedLanguage) {
                        ForEach(AppLanguage.allCases) { lang in
                            Text(lang.nativeName).tag(lang)
                        }
                    }
                    .tint(accent)
                }

                Section(L10n.tr("settings.section.about")) {
                    LabeledContent(L10n.tr("settings.about.name"), value: L10n.tr("app.name"))
                    LabeledContent(L10n.tr("settings.about.version"), value: "1.0")
                }
            }
            .scrollContentBackground(.hidden)
            .background(Color(red: 0.06, green: 0.06, blue: 0.07))
            .navigationTitle(L10n.tr("settings.title"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(L10n.tr("common.done")) { dismiss() }
                        .foregroundStyle(accent)
                }
            }
            .sheet(isPresented: $showPaywall) {
                PaywallSheet()
            }
            .alert(L10n.tr("common.alert.title"), isPresented: Binding(
                get: { storeManager.errorMessage != nil && !showPaywall },
                set: { if !$0 { storeManager.errorMessage = nil } }
            )) {
                Button(L10n.tr("common.ok"), role: .cancel) {}
            } message: {
                Text(storeManager.errorMessage ?? "")
            }
            .fileImporter(
                isPresented: $showFileImporter,
                allowedContentTypes: [.data, .item]
            ) { result in
                if case .success(let url) = result {
                    Task { await modelManager.importLocalFile(from: url) }
                }
            }
        }
        .environment(\.locale, languageManager.locale)
        .environment(\.layoutDirection, languageManager.layoutDirection)
        .preferredColorScheme(.dark)
    }
}
