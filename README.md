# Live Wallpapers

一个面向 macOS（及其他桌面环境）的 **4K 无缝循环微动态壁纸 & 类 Live2D HTML 交互壁纸** 制作与分发仓库。

核心理念：**拒绝廉价全图扭曲和橡皮感**——坚持「真分层拆件（零大羽化）+ AI 遮挡补画 + 刚体关节与次级物理延迟」，在完整保留原画质与人物身份的前提下，做出安静、自然、耐看、首尾无缝衔接的商业级桌面动态壁纸。

## 壁纸目录

| 编号 | 预览 | 名称 | 类型 | 规格 / 特点 | 下载（GitHub Releases） |
|---:|:---:|---|---|---|---|
| **nikki-001-shh** | <img src="wallpapers/nikki-001-shh/preview.jpg" width="200" /> | [nikki-001-shh（嘘）](wallpapers/nikki-001-shh/) | 4K 无缝循环视频 + **HTML 实时鼠标交互** | 3840×2160 / 30fps / 15s；AI 3D 眨眼、指尖贴唇零滑移、鼠标视线追踪、2.5D 转头与发束物理 | [4K MP4](https://github.com/RoB8080/live-wallpapers/releases/download/nikki-001-shh-v1.0/nikki-001-shh-4k.mp4) · [HTML 交互包](https://github.com/RoB8080/live-wallpapers/releases/download/nikki-001-shh-v1.0/nikki-001-shh-interactive.zip) |
| **nikki-002-seaside** | <img src="wallpapers/nikki-002-seaside/preview.jpg" width="200" /> | [nikki-002-seaside（海边比耶）](wallpapers/nikki-002-seaside/) | 4K 无缝循环视频 | 3840×2160 / 30fps / 15s；桥体/气球/海岸线锁定、桥后单向飘移积云、远景人物脚底固定微动、海风卷发 | [4K MP4](https://github.com/RoB8080/live-wallpapers/releases/download/nikki-002-seaside-v1.0/nikki-002-seaside-4k.mp4) |

## 使用方式（macOS & Windows）

### macOS（推荐 Muro）
macOS 系统原生不支持直接将普通 MP4 或 HTML 设为动态壁纸，推荐使用开源免费的原生 Swift/SwiftUI 硬件解码壁纸工具 **[Muro](https://github.com/MrRockySL/Muro)**（支持全屏自动暂停、低电量暂停、仅桌面可见时播放）：
- **4K 无缝视频壁纸**：从对应壁纸的 Release 下载 `*-4k.mp4`，直接拖入 Muro 即可（建议等比填充、关闭额外转场）。
- **HTML 交互壁纸**：下载 `*-interactive.zip` 解压（或直接克隆本仓库使用 `wallpapers/<id>/interactive/` 目录），在 Muro 中导入交互壁纸文件夹即可启用实时鼠标眼神追踪与 2.5D 视差；也可以直接双击 `index.html` 在浏览器中预览。

### Windows（Wallpaper Engine）
- **4K 无缝视频壁纸**：打开 Wallpaper Engine →「从文件打开（Open Wallpaper）」直接选 `*-4k.mp4`。
- **HTML 交互壁纸**：解压 `*-interactive.zip` 后，已内置标准 `project.json` 与封面图 `preview.jpg`，直接在 Wallpaper Engine 中打开 `index.html`（或导入整个文件夹）即可使用，并支持在侧边栏实时调节**视线追踪幅度、转头幅度、自动眨眼与静止巡视**开关。

## 仓库结构

```text
live-wallpapers/
├── README.md                       # 总目录与使用指南
├── docs/
│   └── WORKFLOW.md                 # 标准制作 SOP（零羽化拆件 + AI补画 + QA 验收）
├── tools/
│   ├── verify_qa.py                # 通用 3 轮连续解码 + 接缝/静区 QA 核查脚本
│   ├── publish_release.sh          # 一壁纸一 Release 发布辅助脚本
│   └── requirements.txt            # Python 依赖
└── wallpapers/
    ├── nikki-001-shh/                  # 按 <系列>-<序号>-<主题> 递增编号，每张壁纸独立目录
    │   ├── README.md
    │   ├── preview.jpg
    │   ├── interactive/            # 轻量开箱即用 HTML 交互版（直接入库）
    │   └── pipeline/               # 拆件、4K 渲染与交互导出脚本
    └── nikki-002-seaside/
        ├── README.md
        ├── preview.jpg
        └── pipeline/
```

## 制作与分发规范

- **仓库内 Agent Skill**：[.agents/skills/make-live-wallpaper/SKILL.md](.agents/skills/make-live-wallpaper/SKILL.md)（AI Agent 在本仓库工作时可自动加载，按标准流程制作并发布新壁纸）。
- 完整制作流程与踩坑经验见 [docs/WORKFLOW.md](docs/WORKFLOW.md)。
- **分发策略（一壁纸一 Release）**：每张壁纸使用独立 Tag（`<系列>-<序号>-<主题>-v<版本>`，例如 `nikki-001-shh-v1.0`）发布其 4K MP4 与交互压缩包，后续新增壁纸无需重传历史文件，仓库本身始终保持轻量。

> **免责声明**：本仓库收录的部分壁纸基于游戏截图二次创作，仅用于个人学习、技术研究与非商业桌面美化，原始角色与美术素材版权归原著作权方所有。
