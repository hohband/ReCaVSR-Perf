import SwiftUI

struct SettingsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var modelManager: ModelManager
    @EnvironmentObject private var languageManager: LanguageManager

    @Binding var colorFix: SRColorFix
    @State private var showFileImporter = false

    private let accent = Color(red: 1.0, green: 0.62, blue: 0.04)

    var body: some View {
        NavigationStack {
            Form {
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
