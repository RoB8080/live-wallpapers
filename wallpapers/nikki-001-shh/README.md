# nikki-001-shh · Nikki 嘘（Shh）

![preview](preview.jpg)

## 下载
- **4K 无缝循环视频（3840×2160 / 30fps / 15s / 无声）**：[nikki-001-shh-4k.mp4](https://github.com/RoB8080/live-wallpapers/releases/download/nikki-001-shh-v1.0/nikki-001-shh-4k.mp4)
- **HTML 鼠标交互壁纸包（支持 Muro / 浏览器直接打开）**：[nikki-001-shh-interactive.zip](https://github.com/RoB8080/live-wallpapers/releases/download/nikki-001-shh-v1.0/nikki-001-shh-interactive.zip)

## 动作与技术亮点
- **实时鼠标交互版（`interactive/`）**：
  - AI 生成纯净 3D 眼白底层 + 独立绿金虹膜裁切在眼眶内，鼠标移动时带弹簧阻尼平滑追随视线（并压低向上极限防翻白眼）。
  - Live2D 父子骨骼层级：底部锚定躯干呼吸 → 翅饰 & 下垂长卷发次级滞后 → 头部与贴唇蕾丝手指共刚体零滑移 → 右上马尾绑定头部矩阵。
  - **零大羽化拆件 + AI 补全遮挡底层**：AI 补全了蕾丝手套后方的颈部、黑蕾丝颈饰、珍珠链与粉色立领，以及耳环/黑蝴蝶结后方的粉色大卷发，大幅转头不露白边、不露双影。
  - 持续随机自然眨眼 + 点击屏幕任意处触发轻眨眼；静止 5.5 秒后自动进入柔和巡视待机。
- **4K 无缝循环视频版（`pipeline/`）**：
  - 3840×2160 / 30fps / 15s（450 帧），H.264 High 5.1 / BT.709 / yuv420p。
  - AI 3D 半闭/闭眼素材 + 沿 `-14°` 眼轴方向性眼睑帘幕过渡，零虹膜重影。
  - 3 轮连续解码（1350 帧）轮间最大差 `0.000`，静态背景最大平均偏差 `0.0001`。
