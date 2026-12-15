---
name: make-live-wallpaper
description: 将静态高分辨率图片制作为 4K 无缝循环微动态壁纸（MP4）与类 Live2D 鼠标交互壁纸（HTML，兼容 macOS Muro 与 Windows Wallpaper Engine），并按「系列-序号-主题」发布到 live-wallpapers 仓库与 GitHub Releases。
---

# Make Live Wallpaper

将单张原始高分辨率底图制作成**无橡皮感、无白边、首尾无缝**的 4K 动态壁纸与实时交互壁纸，并发布到本仓库。

## 命名与目录规范

- 壁纸 ID：`系列-序号-主题`（序号三位递增，如 `nikki-001-shh`、`nikki-002-seaside`）。
- 仓库内目录：`wallpapers/<id>/`
  - `README.md`、`preview.jpg`（1280×720）
  - `pipeline/`（`build_layers.py`、`render_4k.py`、`export_interactive.py`）
  - `interactive/`（`index.html`、`rig.json`、`project.json`、`preview.jpg`、`assets/*.png`）
- 大文件（4K MP4、原图、中间缓存）**不入 Git**；成片走**一壁纸一 Release**（Tag：`<id>-v1.0`）。

## 端到端流程

### 1. 标定与规划
- 仅用原始底图，禁止从压缩视频抽帧；过程文件放外部工作目录。
- 输出带坐标网格参考图，标定：刚体枢轴（颈/腕/踝）、柔性发根、绝对静态区（建筑/桥梁/前景/地平线）。

### 2. AI 局部素材与遮挡补画
- **闭眼/半闭眼**（1024×1024 局部裁切）：仅改眼睑，保持光照/发丝/配饰像素级一致；可并行多引擎生成择优。
- **纯净眼白（交互版）**：AI 移除虹膜生成带真实上睑阴影的眼白底层。
- **被遮挡底层补全**：对运动后可能露出的后层（颈/衣领/胸口、后发、人物背后海面/天空）做 AI 补画，**禁止仅用最近像素拉伸敷衍**。
- **配准**：所有 AI 局部图必须用排除变化区的 `cv2.findTransformECC`（`MOTION_AFFINE`）对齐到亚像素级。

### 3. 零大羽化拆件铁律（防白边/白线/双影）
- **禁止部件间大范围软羽化**：前层一旦移位，双方羽化区按 Porter-Duff Over 叠加总 Alpha 仅 `0.75 < 1.0`，必然透出底色形成白边。
- **前层锐利切边**：沿真实物体轮廓（袖口/耳环/发束）走线，仅留 1–2 px 抗锯齿（`blur=2`），不横切连续衣物或皮肤。
- **后层实心不挖洞**：后层在前层遮挡下保持 `alpha = 1.0`，并严格裁除超出自身解剖边界的残留毛发/饰品，防止移位露出双影。

### 4. 动作与交互设计
- **刚体与父子层级**：
  - 躯干锚定底边防漂浮；接触点（如指尖贴唇）与头部共享同一刚体矩阵保证 0 滑移；
  - 马尾等头部附属后层必须挂在头部变换矩阵下，仅叠加局部弹簧滞后。
- **眨眼**：Open → Half → Closed 沿眼轴做方向性帘幕过渡，消除线性淡入淡出的虹膜重影；禁止压扁眼球。
- **眼动追踪（交互版）**：
  - 用实心椭圆抠虹膜（勿按差值阈值抠，否则会挖掉边缘高光）；
  - 垂直偏移设向下基线并压低向上极限（防翻白眼），严格裁切在眼眶多边形内。
- **无缝循环与云层**：
  - `CubicSpline(..., bc_type="periodic")` 设计非对称呼吸（吸气-停顿-呼气-静息），采样 `[0, T)` 避免端点重复；
  - 云层用水平周期椭圆积云团恒速单向滚动（`v * T = period`），严禁来回摆动或竖纹。
- **双端交互兼容**：`interactive/` 内置 `project.json`（参考 `references/project.template.json`）并在 `index.html` 接入 `window.wallpaperPropertyListener`，同时兼容 macOS Muro、Windows Wallpaper Engine 与浏览器 `file://` 直接打开。

### 5. 渲染与强制验收
- **4K MP4 规格**：`3840×2160`、30 fps、15s（450 帧）、无声、`libx264` High 5.1、`crf 16`、`yuv420p`、`bt709`、`+faststart`。
- **量化验收**：运行 `python tools/verify_qa.py <scene> <mp4> <qa_dir>`，确认 3 轮连续解码（1350 帧）轮间差 `0.000`、接缝连续、静区锁定。
- **1:1 视觉目检（不可跳过）**：必须检查眨眼逐帧、接触点、接缝前后（447..2）、以及交互版极端偏转角（`±3.5°`），确认无白边、无双影、无穿帮。
- **交互版运行时检查**：用 Node 模拟 DOM 执行 `<script>` 与 `wallpaperPropertyListener.applyUserProperties`，确认零语法/引用错误。

### 6. 入库与发布
1. 将预览图、脚本和交互版放入 `wallpapers/<id>/`，更新根目录 `README.md` 表格并推送 `main`。
2. 打包交互目录并发布独立 Release：
   ```bash
   ./tools/publish_release.sh <id>-v1.0 "<id> (v1.0)" /path/to/<id>-4k.mp4 /path/to/<id>-interactive.zip
   ```
