# 基于轨迹反演的物理力律训练平台

本仓库整理了一个面向竞赛展示与教学复算的本地训练平台。平台把轨迹数据分析流程组织为一条清晰链路：数据体检、目标量构造、物理特征算符生成、深度学习闭包训练、SISSO-style 显式公式搜索、结果图表输出与 AI 辅助讲解。

当前版本聚焦“二体毛细浮子接触前体系”。仓库提供 React 前端、FastAPI 本地后端、示例 CSV、预置毛细二体结果和 GitHub Pages 静态展示配置。GitHub Pages 只承载前端展示；完整训练与 AI 接口调用需要在本地启动 Python 后端。

## 项目亮点

- 以轨迹长表 CSV 为入口，检查轨迹编号、时间列、粒子编号和二维坐标是否足以构造二体距离。
- 自动构造二体接近距离 `r(t)` 与靠近速度 `v_app=-dr/dt`。
- 深度学习模型与 SISSO-style 显式公式共用同一套训练/验证划分，便于公平比较。
- 输出模型指标、显式公式、入选特征、相关性矩阵、搜索路径、预测散点和残差图。
- AI 模块只读取结果摘要、公式和图像文本摘要，用于教学解释，不上传完整 CSV，也不生成可执行代码。
- 内置预置毛细二体结果，适合现场展示；同时保留 CSV 上传体检和轻量训练链路。

## 仓库结构

```text
.
├─ src/                         # React 前端源码
├─ public/figures/              # 静态展示图
├─ sample_data/                 # 可上传测试 CSV
├─ backend/
│  ├─ app/main.py               # FastAPI 后端与训练接口
│  ├─ data/capillary/           # 预置毛细二体指标、公式和图表
│  ├─ requirements.txt          # Python 依赖
│  └─ README.md                 # 后端接口说明
├─ docs/
│  └─ report_appendix_link.md   # 报告附录链接写法
├─ .github/workflows/           # GitHub Pages 自动部署
├─ package.json
└─ README.md
```

## 快速启动

### 1. 启动后端

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

后端默认地址：

```text
http://127.0.0.1:8000
```

健康检查：

```text
http://127.0.0.1:8000/api/health
```

### 2. 启动前端

```powershell
npm install
npm run dev
```

前端默认地址：

```text
http://127.0.0.1:5173
```

### 3. 构建静态页面

```powershell
npm run build
npm run preview
```

构建后的 `dist/` 可由 GitHub Pages 托管。注意：Pages 只展示前端页面；训练接口仍需本地后端。

## CSV 输入规范

上传 CSV 采用长表结构，最低需要以下字段：

| 字段 | 含义 |
|---|---|
| `trajectory_id` | 轨迹或实验窗口编号 |
| `frame` 或 `t` | 帧号或时间 |
| `particle_id` | 粒子编号 |
| `x` | 二维坐标 x |
| `y` | 二维坐标 y |

推荐字段：

| 字段 | 含义 |
|---|---|
| `condition` | 实验条件，例如初始距离或组别 |
| `visible` | 是否可见 |
| `confidence` | 图像识别置信度 |
| `fps` | 帧率 |
| `unit` | 坐标单位 |

如果数据已经给出 `distance_mm` 与 `approach_speed_mm_s`，平台也可以直接把它们作为二体距离表读取。

## 训练与输出

本地训练任务会输出到：

```text
backend/artifacts/jobs/<job_id>/
```

每个任务包含：

- `tables/metrics_summary.csv`：模型指标表。
- `tables/sisso_selected_terms.csv`：SISSO-style 入选项和系数。
- `tables/feature_library.csv`：候选特征算符库。
- `figures/`：相关性矩阵、搜索路径、预测散点、残差分布、深度学习曲线等。
- `reports/formula_report.md`：公式报告。
- `reports/figure_text_summaries.json`：图像文本摘要，供 AI 解释图表使用。
- `result_manifest.json`：结果总清单。

## AI 辅助解释

AI 模块支持 DeepSeek 或兼容 OpenAI 风格的接口。使用时在网页中填写：

- 接口地址，例如 `https://api.deepseek.com`
- 模型名，例如 `deepseek-v4-pro`
- 个人 API key

安全边界：

- API key 只保存在当前浏览器会话中，不写入仓库。
- 后端只发送结果摘要、公式、入选特征和图像文本摘要。
- 不发送完整 CSV，不把 AI 回答作为新的物理结论。
- AI 只承担教学解释、公式拆解和结果关系说明。

## GitHub Pages 部署

本仓库包含 `.github/workflows/deploy-pages.yml`。推送到 GitHub 后，可以在仓库设置中启用 GitHub Pages，并选择 GitHub Actions 作为发布源。

推荐仓库描述：

```text
Local training and teaching platform for trajectory-based physical law discovery.
```

推荐 topics：

```text
physics, trajectory-analysis, sisso, machine-learning, fastapi, react, capillary-interaction, education
```

## 报告附录中的链接写法

可在竞赛报告附录中写：

```text
项目平台与可复算材料已整理为在线页面和代码仓库。展示页面包含平台功能、示例数据、训练结果截图和使用流程；代码仓库提供本地运行说明、示例 CSV、前端页面和后端训练接口。完整训练需在本地启动 Python 后端，不在网页端上传 API key 或完整原始数据。

平台展示页：https://wanqiu-qwq.github.io/physical-law-training-platform/
代码仓库：https://github.com/wanqiu-qwq/physical-law-training-platform
```

## 版本边界

当前版本是竞赛报告配套平台，主要用于展示和复算“二体毛细接触前体系”的训练闭环。它不宣称能够对任意物理体系自动发现唯一微观机制；更合适的定位是把轨迹反演、物理特征构造、显式公式筛选和教学解释组织成可操作流程。
