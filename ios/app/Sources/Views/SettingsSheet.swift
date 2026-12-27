import SwiftUI

struct SettingsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var modelManager: ModelManager
    @EnvironmentObject private var session: InferenceSession

    @Binding var colorFix: SRColorFix
    @State private var showFileImporter = false

    var body: some View {
        NavigationStack {
            Form {
                Section("本地 AI 模型") {
                    switch modelManager.state {
                    case .missing:
                        HStack(spacing: 12) {
                            Image(systemName: "arrow.down.circle")
                                .font(.title3)
                                .foregroundStyle(.orange)
                            VStack(alignment: .leading, spacing: 2) {
                                Text("未导入 ReCaVSR 模型")
                                    .font(.subheadline.weight(.semibold))
                                Text("可从「文件」App 导入 recavsr_ios_v3_sub3g.bin（3.00 GiB，兼容 v2 / v1）")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Button("从文件导入模型包") {
                            showFileImporter = true
                        }
                    case .verifying:
                        HStack(spacing: 10) {
                            ProgressView()
                            Text("正在校验模型完整性…")
                        }
                    case .downloading(let p):
                        ProgressView(value: p)
                    case .ready(let bytes):
                        let gib = Double(bytes) / (1024 * 1024 * 1024)
                        HStack(spacing: 12) {
                            Image(systemName: "checkmark.seal.fill")
                                .font(.title3)
                                .foregroundStyle(.green)
                            VStack(alignment: .leading, spacing: 2) {
                                Text("ReCaVSR 混合精度模型已就绪")
                                    .font(.subheadline.weight(.semibold))
                                Text(String(format: "本地占用 %.2f GiB · 离线可用", gib))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Button("删除本地模型", role: .destructive) {
                            modelManager.deletePackage()
                        }
                    case .failed(let msg):
                        Label(msg, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                            .font(.caption)
                        Button("重新导入") {
                            showFileImporter = true
                        }
                    }
                }

                Section("画质与性能") {
                    Picker("色彩优化", selection: $colorFix) {
                        ForEach(SRColorFix.allCases) { c in
                            Text(c.label).tag(c)
                        }
                    }
                    LabeledContent("自动分片", value: "\(session.selectMaxSafeTileSize())×\(session.selectMaxSafeTileSize())")
                    LabeledContent("设备档位", value: session.memoryTier.displayName)
                }

                Section("关于") {
                    LabeledContent("引擎架构", value: "Metal · W4/W8 混合流式")
                    LabeledContent("版本", value: "0.1.0")
                }
            }
            .navigationTitle("设置")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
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
    }
}
