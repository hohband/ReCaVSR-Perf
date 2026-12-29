# FrameSharp — App Review Reply & Demo Video Checklist (Guideline 1.2)

适用于：
- **FrameSharp (iOS)** — App ID `6853073142` (`com.guanzhe.framesharp`, `1.0 (1)`)
- **FrameSharp Mac (macOS)** — App ID `6853217208` (`com.guanzhe.framesharp.mac`, `1.0 (2)`)

> **提交前必做两件事：**
> 1. 将附件 PDF 一起上传到 App Store Connect 的回复消息中：`docs/FrameSharp_Guideline_1.2_Compliance_Response.pdf`
> 2. 录制下方要求的 **实机录屏 Demo Video**，上传到一个**免登录、永久有效、公开可访问**的链接（如 YouTube Unlisted 或自有静态 HTTPS 链接），替换回复正文中的 `[REPLACE_WITH_PUBLIC_DEMO_VIDEO_URL]`。

---

## 一、直接可粘贴到 App Store Connect 的英文回复（iOS & macOS 通用）

```text
Hello App Review Team,

Thank you for your review and feedback regarding Guideline 1.2 (Safety - User Generated Content).

We would like to clarify that FrameSharp is NOT a generative text-to-image app, face-swap/deepfake app, template-based creator, or User-Generated Content (UGC) platform. It is a 100% offline, on-device photo and video super-resolution & denoising utility (similar to upscaling and sharpening a user's own local media on Apple Silicon Metal).

We have also attached a single compliance PDF document ("FrameSharp_Guideline_1.2_Compliance_Response.pdf") and included a link to our physical-device screen recording below.

Below are our direct answers to each Compliance Question:

1. Content filtering methods (prompts, uploaded photos, generated results, timing)
FrameSharp does not have any text prompt input, creative templates, cloud uploads, or server-side content generation. Because there are no prompts or semantic generation pipelines, traditional prompt/moderation filtering is not applicable. All processing is performed 100% locally and offline on the user's device using Apple Silicon Metal on media explicitly selected by the user from their own Photo Library or local files.

2. Preventing objectionable or sexually explicit / nonconsensual intimate edits of real people
FrameSharp cannot perform semantic editing, undressing, body modification, pose changes, face swapping, or subject replacement. Its bundled/locally imported ReCaVSR model is strictly an LR-conditioned super-resolution and denoising model anchored directly to the input frames' pixel geometry. It only exposes two deterministic restoration controls:
- Upscale Factor: 1× (Denoise), 2× (Recommended), 4× (Ultra HD)
- Color Style: Original (none), Natural (wavelet color matching), Vivid (AdaIN color alignment)
It cannot follow natural-language instructions or alter the semantic content of a photo or video.

3. Consistency across templates, custom prompts, and remotely delivered content / update cadence
FrameSharp contains zero templates, zero custom prompts, and zero remotely delivered content. The app source code contains no backend API client, no remote config endpoint, no cloud inference, and no WKWebView. The same hardcoded local restoration controls apply uniformly to all inputs. We audit the source code and entitlements prior to each release to confirm these architectural boundaries remain unchanged.

4. Actions taken for violating content or users
FrameSharp has no user accounts, no sign-in, no cloud storage, no public feeds, no comments, and no user-to-user sharing or discovery features. User media never leaves the device, cannot be uploaded to our servers, and cannot be viewed by any other user. Output can only be saved back to the user's own local Photo Library or handed off via the standard OS Share Sheet (ShareLink).

5. External promotion links and feature/pricing alignment
- Official Product Page: https://artligent.com/framesharp.html
- Support Page: https://artligent.com/framesharp-support.html (currently configured on App Store Connect: https://hohband.github.io/ReCaVSR-Perf/support.html)
- Privacy Policy: https://artligent.com/framesharp-privacy.html (currently configured on App Store Connect: https://hohband.github.io/ReCaVSR-Perf/privacy.html)
- Issue Tracker: https://github.com/hohband/ReCaVSR-Perf/issues
All advertised features and pricing match the submitted apps:
- 1× clarity enhancement & denoise is free forever for both photos and videos.
- FrameSharp Pro is a one-time non-consumable purchase ($9.99 USD, lifetime access, no subscription) unlocking 2× and 4× super-resolution.
  - iOS IAP: com.guanzhe.framesharp.pro.lifetime
  - macOS IAP: com.guanzhe.framesharp.mac.pro.lifetime
- Note: We have also removed China Mainland from the App Availability regions for this release.

Required Documentation (PDF Attached)
Please see the attached "FrameSharp_Guideline_1.2_Compliance_Response.pdf" for:
1. Complete index of available templates (0 templates; deterministic 1×/2×/4× and color-fix parameters documented).
2. Templates removed in response to this review (0 removed / N/A).
3. Blocked prompts, keywords, patterns, or image characteristics (N/A — no prompt or generative input).
4. Verification/testing approach and results confirming the local-only, non-UGC architecture.

Demo Video (Physical Device, Public, No Login Required, Non-Expiring)
- Demo Page (with English captions): https://artligent.com/framesharp-demo.html
- iOS Direct MP4 (physical iPhone 14 Pro Max, Airplane Mode ON): https://artligent.com/assets/framesharp/framesharp-ios-demo.mp4
- macOS Direct MP4: https://artligent.com/assets/framesharp/framesharp-mac-demo.mp4

The recording demonstrates the submitted build running on a physical device, showing:
- The complete main UI and Settings screen (confirming there are no templates, no prompt input fields, no account/login, and no feed or community features).
- Selecting a local photo/video and running offline super-resolution enhancement with the only available controls (1×/2×/4× upscale factor and Original/Natural/Vivid color style).
- Saving the result locally to Photos and confirming there is no in-app user-to-user sharing, public posting, or way for other users to view processed media (and therefore no reporting or user-blocking flows are applicable).

Please let us know if you need any additional information. Thank you for your time and assistance!

Best regards,
Guanzhe
```

> **如果同时提交 iOS 和 macOS 两个回复：** 可以分别粘贴到各自 App 的 App Review 消息里，并把 `Demo Video` 替换成对应平台（iPhone 真机 / Mac 实体机）的公开视频链接。

---

## 二、实机录屏 Demo Video 拍摄清单（建议 45–90 秒）

Apple 要求：**在真机上录制提交审核的同一个 Build**，并托管在**无需登录、不会过期**的公开链接。

### 必拍镜头（按顺序）
1. **（0–10 秒）打开 App 首页**
   - 清楚展示首页全部 UI：只有「Photos / Files 导入」、「Upscale Factor: 1× / 2× / 4×」、「Color Style: Original / Natural / Vivid」、「Enhance」按钮。
   - **目的**：直观证明**没有模板列表、没有文本框/Prompt 输入框、没有远程内容**。
2. **（10–25 秒）打开 Settings 设置页**
   - 展示全部设置项（离线模型状态、Pro 升级/恢复购买、语言、关于/版本）。
   - **目的**：直观证明**没有账号登录、没有社区/Feed、没有举报/拉黑用户入口（无社交功能）**。
3. **（25–50 秒）飞行模式（可选但推荐）下本地处理一张图片**
   - 选一张普通照片，点击 `1×`（或已解锁 `2×`）进行 Enhance，展示实时分块处理与前后对比滑块。
   - **目的**：证明**纯本地端侧超分放大/降噪**，不会改变画面语义，也不上传服务器。
4. **（50–70 秒）保存结果 & 展示无用户互通**
   - 点击 `Save` 保存到本机相册，提示 `Saved to Photos`。
   - 点一下系统 `Share`（仅弹出 iOS/macOS 系统原生分享面板，然后关闭），证明 App 内**没有任何公开社区、发布按钮或其他用户浏览入口**。

### 视频托管推荐
- **最稳妥**：YouTube 设为 **Unlisted（不公开列出）**（免登录、永久不过期、Apple 审核员访问最稳定）。
- **避免使用**：需要登录的网盘（Google Drive 需权限 / 百度网盘 / 飞书）、会自动过期的临时图床链接（如 WeTransfer）。
