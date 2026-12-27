# ReCaVSR iOS App

纯端侧图像与视频超分 iOS App 工程（基于 **W8A16-G128 + `mmap` 逐层流式 + Apple Silicon Metal**）。

## 目录结构

- `Sources/Models/SRTypes.swift`：核心配置、内存档位与权重包常量（4.958 GiB / SHA-256）
- `Sources/Media/ImageTilePipeline.swift`：单图 32 对齐分块（512/768/1152）与 96 px 线性羽化融合
- `Sources/Media/VideoStreamPipeline.swift`：AVFoundation 流式视频读写（21/8 帧调度、HEVC/H.264 编码、无损音轨透传）
- `Sources/Services/ModelManager.swift`：本地文件导入、流式 SHA-256 校验、排除 iCloud 备份
- `Sources/Services/InferenceSession.swift`：内存档位探测、热状态监测降温保护、取消令牌与推理调度
- `Sources/Views/ContentView.swift`：SwiftUI 主界面
- `ReCaVSR.entitlements`：启用 `com.apple.developer.kernel.increased-memory-limit`
- `ReCaVSR-Bridging-Header.h`：桥接 `../engine/include/recavsr_metal.h`
- `project.yml`：XcodeGen 工程描述文件

## 生成 Xcode 工程并真机部署

```bash
brew install xcodegen   # 如尚未安装
cd ios/app
xcodegen generate
open ReCaVSR.xcodeproj
```

1. 在 Xcode **Signing & Capabilities** 中选择你的 Apple Developer 团队（`increased-memory-limit` 需要真机签名）。
2. 编译并安装到 iPhone（推荐 8 GB RAM 及以上机型：iPhone 15 Pro / 16 / 16 Pro / 17 Pro）。
3. 通过 Finder 文件共享 / AirDrop / Files App 将 `recavsr_ios_v1.bin`（及同目录 `manifest.json`）导入 App 即可离线校验运行。

## macOS 端侧引擎验证

```bash
cmake -S ios/engine -B ios/engine/build -G Ninja
cmake --build ios/engine/build
./ios/engine/build/recavsr_metal_smoke ./ios/engine/build/quant_dequant.metal
./ios/engine/build/recavsr_pkg_verify ios/work/pkg_v1/recavsr_ios_v1.bin
./ios/engine/build/recavsr_real_smoke ios/work/pkg_v1/recavsr_ios_v1.bin ios/work/pkg_v1/manifest.json ios/engine/build
./ios/engine/build/recavsr_pipeline_bench ios/work/pkg_v1/recavsr_ios_v1.bin ios/work/pkg_v1/manifest.json
```
