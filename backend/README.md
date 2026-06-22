# 本地训练后端

后端使用 FastAPI，负责数据体检、目标量构造、特征算符生成、训练任务执行、结果文件托管和 AI 辅助解释代理。

## 启动

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## 核心接口

- `GET /api/health`
- `POST /api/datasets/inspect`
- `POST /api/ai/propose-plan`
- `POST /api/training/start`
- `GET /api/training/{job_id}/status`
- `GET /api/training/{job_id}/results`
- `POST /api/ai/explain-training-result`

## 数据边界

- 第一版聚焦二体毛细接触前体系。
- 预置场景读取 `backend/data/capillary/` 中的轻量指标、公式和图表。
- 上传 CSV 会走本地轻量重算链路，用于展示数据体检和训练复算能力。
- AI 只接收指标、公式、入选特征和图表文字摘要，不接收完整原始 CSV。

