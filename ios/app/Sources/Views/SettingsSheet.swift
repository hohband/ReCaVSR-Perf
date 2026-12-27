import SwiftUI

struct SettingsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var modelManager: ModelManager

    @Binding var colorFix: SRColorFix
    @State private var showFileImporter = false

    private let accent = Color(red: 1.0, green: 0.62, blue: 0.04)

    var body: some View {
        NavigationStack {
            Form {
                Section("离线高清资源") {
                    switch modelManager.state {
                    case .missing:
                        HStack(spacing: 12) {
                            Image(systemName: "externaldrive.badge.plus")
                                .font(.title3)
                                .foregroundStyle(accent)
                            VStack(alignment: .leading, spacing: 2) {
                                Text("尚未导入")
                                    .font(.subheadline.weight(.semibold))
                                Text("导入后无需联网即可处理照片和视频")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Button("从文件导入") {
                            showFileImporter = true
                        }
                        .foregroundStyle(accent)
                    case .verifying:
                        HStack(spacing: 10) {
                            ProgressView()
                                .tint(accent)
                            Text("正在准备离线资源…")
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
                                Text("已就绪")
                                    .font(.subheadline.weight(.semibold))
                                Text(String(format: "占用空间 %.1f GB · 离线可用", gib))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Button("移除离线资源", role: .destructive) {
                            modelManager.deletePackage()
                        }
                    case .failed(let msg):
                        Label(msg, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                            .font(.caption)
                        Button("重新导入") {
                            showFileImporter = true
                        }
                        .foregroundStyle(accent)
                    }
                }

                Section("画面风格") {
                    Picker("色彩风格", selection: $colorFix) {
                        ForEach(SRColorFix.allCases) { c in
                            Text(c.label).tag(c)
                        }
                    }
                    .tint(accent)
                }

                Section("关于") {
                    LabeledContent("名称", value: "清帧")
                    LabeledContent("版本", value: "1.0")
                }
            }
            .scrollContentBackground(.hidden)
            .background(Color(red: 0.06, green: 0.06, blue: 0.07))
            .navigationTitle("设置")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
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
        .preferredColorScheme(.dark)
    }
}
