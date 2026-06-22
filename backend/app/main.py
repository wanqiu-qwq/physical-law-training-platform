from __future__ import annotations

import io
import http.client
import json
import math
import shutil
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

try:
    from scipy.special import k1 as scipy_k1
except Exception:  # pragma: no cover - scipy is optional for this local app
    scipy_k1 = None


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
ARTIFACT_ROOT = BACKEND_ROOT / "artifacts"
JOBS_ROOT = ARTIFACT_ROOT / "jobs"
CAPILLARY_ROOT = BACKEND_ROOT / "data" / "capillary"
CAPILLARY_TABLES = CAPILLARY_ROOT / "tables"
SECTION4_FIGURES = CAPILLARY_ROOT / "figures"

JOBS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Physical Law Training Console", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACT_ROOT)), name="artifacts")


DATASETS: dict[str, dict[str, Any]] = {}
PLANS: dict[str, dict[str, Any]] = {}
JOBS: dict[str, dict[str, Any]] = {}


class InspectRequest(BaseModel):
    preset_scenario: str | None = None
    csv_text: str | None = None
    filename: str | None = None
    scenario_hint: str | None = "capillary_pair_approach"
    fps: float | None = 60.0
    unit: str | None = None


class AiPlanRequest(BaseModel):
    dataset_id: str
    user_physics_note: str = ""
    api_provider: str | None = None


class TrainingStartRequest(BaseModel):
    dataset_id: str
    plan_id: str | None = None
    run_name: str | None = None
    confirmed_by_user: bool = False


class ExplainResultsRequest(BaseModel):
    job_id: str
    focus: str | None = None


class ExplainTrainingResultRequest(BaseModel):
    job_id: str
    question: str
    endpoint: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-pro"
    api_key: str
    thinking_enabled: bool = True
    reasoning_effort: str = "high"


class AiChatRequest(BaseModel):
    endpoint: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-pro"
    api_key: str
    question: str
    context: str = ""
    thinking_enabled: bool = True
    reasoning_effort: str = "high"


def _compact_number(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6)
    return value


def _compact_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    keep = [
        "model",
        "split",
        "role",
        "candidate_count",
        "selected_count",
        "train_r2",
        "test_r2",
        "test_mae",
        "test_rmse",
        "formula",
    ]
    return {key: _compact_number(row.get(key)) for key in keep if key in row}


def _compact_selected_term(row: dict[str, Any]) -> dict[str, Any]:
    keep = ["model", "split", "rank", "name", "group", "formula", "interpretation", "coefficient", "intercept"]
    compact = {key: _compact_number(row.get(key)) for key in keep if key in row}
    if "coefficient" in compact and isinstance(compact["coefficient"], float):
        compact["coefficient"] = round(compact["coefficient"], 8)
    if "intercept" in compact and isinstance(compact["intercept"], float):
        compact["intercept"] = round(compact["intercept"], 8)
    return compact


def _figure_summary(figure: dict[str, Any]) -> dict[str, str]:
    figure_id = str(figure.get("id", ""))
    purpose_map = {
        "sisso_correlation_matrix": "展示入选特征与目标量之间的相关性结构，用于回答哪些算符先被算法看见。",
        "sisso_search_path": "展示稀疏公式从候选库逐步加入项的过程，用于解释公式如何产生。",
        "prediction_scatter": "展示测试集预测值与真实值的一致性，以及残差是否集中。",
        "residual_distribution": "展示 SISSO 与深度学习模型的残差形态。",
        "dl_loss_curve": "展示深度学习模型训练是否收敛。",
        "dl_identification": "展示深度学习闭包识别效果。",
        "ideal_residual": "展示理论主干嵌入后的残差修正效果。",
    }
    return {
        "id": figure_id,
        "title": str(figure.get("title", "")),
        "purpose": purpose_map.get(figure_id, "训练结果配图摘要。"),
    }


def _compact_prediction_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    residual = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    if residual.size == 0:
        return {}
    slope = None
    intercept = None
    if np.nanstd(y_true) > 1e-12 and np.isfinite(y_true).all() and np.isfinite(y_pred).all():
        slope, intercept = np.polyfit(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float), 1)
    return {
        "sample_count": int(residual.size),
        "residual_mean": _compact_number(float(np.mean(residual))),
        "residual_std": _compact_number(float(np.std(residual))),
        "residual_median": _compact_number(float(np.median(residual))),
        "residual_q05": _compact_number(float(np.quantile(residual, 0.05))),
        "residual_q95": _compact_number(float(np.quantile(residual, 0.95))),
        "fit_slope_pred_vs_true": _compact_number(float(slope)) if slope is not None else None,
        "fit_intercept_pred_vs_true": _compact_number(float(intercept)) if intercept is not None else None,
    }


def _metric_lookup(metrics: list[dict[str, Any]], model: str, split: str | None = None) -> dict[str, Any] | None:
    for item in metrics:
        if item.get("model") != model:
            continue
        if split is not None and item.get("split") != split:
            continue
        return item
    return None


def _matrix_top_pairs(corr: pd.DataFrame, target: str = "v_app", limit: int = 6) -> list[dict[str, Any]]:
    if target not in corr.columns:
        return []
    values = corr[target].drop(labels=[target], errors="ignore").dropna()
    rows = []
    for name, value in values.reindex(values.abs().sort_values(ascending=False).index).head(limit).items():
        rows.append({"feature": str(name), "corr_with_target": _compact_number(float(value))})
    return rows


def _matrix_strong_pairs(corr: pd.DataFrame, limit: int = 6) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    columns = list(corr.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            if left == "v_app" or right == "v_app":
                continue
            value = corr.loc[left, right]
            if pd.isna(value):
                continue
            pairs.append({"left": str(left), "right": str(right), "corr": _compact_number(float(value))})
    pairs.sort(key=lambda item: abs(float(item["corr"] or 0)), reverse=True)
    return pairs[:limit]


def build_local_figure_text_summaries(
    features_df: pd.DataFrame,
    group6: SearchResult,
    group10: SearchResult,
    mlp: dict[str, Any],
) -> list[dict[str, Any]]:
    cols = group6.selected + ["v_app"]
    corr = features_df[cols].corr().fillna(0.0)
    sisso_stats = _compact_prediction_stats(group6.y_test, group6.y_pred)
    mlp_stats = _compact_prediction_stats(mlp["y_test"], mlp["y_pred"])
    losses = [float(item) for item in mlp.get("loss_curve") or []]
    loss_summary = {
        "epoch_count": len(losses),
        "initial_loss": _compact_number(losses[0]) if losses else None,
        "final_loss": _compact_number(losses[-1]) if losses else None,
        "min_loss": _compact_number(min(losses)) if losses else None,
        "relative_drop": _compact_number((losses[0] - losses[-1]) / abs(losses[0])) if len(losses) > 1 and abs(losses[0]) > 1e-12 else None,
    }
    return [
        {
            "figure_id": "sisso_correlation_matrix",
            "title": "SISSO 入选特征相关性矩阵",
            "chart_type": "correlation_matrix",
            "axes": {"x": "入选特征与目标量 v_app", "y": "入选特征与目标量 v_app"},
            "key_values": {
                "top_corr_with_target": _matrix_top_pairs(corr),
                "strong_feature_feature_corr": _matrix_strong_pairs(corr),
            },
            "ai_readable_summary": "该图把整轨迹六项 SISSO 公式的入选特征与目标量 v_app 做相关性矩阵，帮助判断哪些特征先被公式搜索看见，以及入选项之间是否存在共线关系。",
            "interpretation": "若理论主干项、最近距离变化项或速度历史项同时与 v_app 高相关，说明二体接触前速度不是单一当前距离律可以充分概括。",
            "limits": "相关性矩阵只描述线性相关和共线性，不等于单独的因果证明。",
        },
        {
            "figure_id": "sisso_search_path",
            "title": "SISSO 搜索路径",
            "chart_type": "sparse_search_path",
            "axes": {"x": "稀疏项数", "y": "训练集 R^2"},
            "key_values": {
                "group6_path": group6.path,
                "group10_path": group10.path,
                "group6_coefficients": {name: _compact_number(group6.coefficients[name]) for name in group6.selected},
            },
            "ai_readable_summary": "该图记录 SISSO-style 前向稀疏搜索每一步加入的特征、训练集 R^2 的提升，以及最终六项公式各项系数。",
            "interpretation": "搜索路径用于说明公式不是一次性抛出的结果，而是从候选特征库中逐步筛选得到；早期进入的项通常承担主要解释量。",
            "limits": "搜索路径体现当前候选库和划分下的稀疏选择顺序，不代表这些项是唯一可能的表达方式。",
        },
        {
            "figure_id": "prediction_scatter",
            "title": "预测-真实散点",
            "chart_type": "prediction_scatter",
            "axes": {"x": "真实 v_app", "y": "预测 v_app"},
            "key_values": {
                "sisso": {"test_r2": _compact_number(group6.test_r2), "test_rmse": _compact_number(group6.test_rmse), **sisso_stats},
                "memory_pair_net": {
                    "test_r2": _compact_number(mlp["test_r2"]),
                    "test_rmse": _compact_number(mlp["test_rmse"]),
                    **mlp_stats,
                },
            },
            "ai_readable_summary": "该图比较测试集中 SISSO-style 六项公式和 MemoryPairNet 的预测值是否贴近真实值。点越接近对角线，说明模型对接近速度的预测越一致。",
            "interpretation": "若两类模型都贴近对角线，说明显式公式和非线性记忆模型对同一目标给出相近支持；若深度学习略好，则说明仍可能存在非线性历史修正空间。",
            "limits": "散点图评价预测一致性，不直接给出微观力的唯一形式。",
        },
        {
            "figure_id": "residual_distribution",
            "title": "残差分布",
            "chart_type": "residual_histogram",
            "axes": {"x": "预测值 - 真实值", "y": "样本数"},
            "key_values": {"sisso": sisso_stats, "memory_pair_net": mlp_stats},
            "ai_readable_summary": "该图比较 SISSO-style 公式和 MemoryPairNet 在测试集上的残差分布宽度、偏移方向和尾部范围。",
            "interpretation": "残差均值接近零说明系统偏差较小，标准差和 5%-95% 区间越小，说明模型误差越集中。",
            "limits": "残差分布能反映预测误差结构，但不能替代独立物理机制检验。",
        },
        {
            "figure_id": "dl_loss_curve",
            "title": "深度学习 loss 曲线",
            "chart_type": "training_curve",
            "axes": {"x": "迭代轮次", "y": "loss"},
            "key_values": loss_summary,
            "ai_readable_summary": "该图记录 MemoryPairNet-lightweight 训练过程中的 loss 随迭代变化，用来判断训练是否稳定收敛。",
            "interpretation": "若 loss 从初始值明显下降并趋于平稳，说明深度学习补充模型完成了有效拟合，而不是训练未收敛造成的偶然结果。",
            "limits": "loss 曲线只说明优化过程，不能单独证明物理解释正确。",
        },
    ]


def build_preset_figure_text_summaries(
    metrics: list[dict[str, Any]],
    selected_df: pd.DataFrame,
    feature_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    group6 = _metric_lookup(metrics, "direct_physical_siiso_6", "group_holdout") or {}
    group10 = _metric_lookup(metrics, "direct_physical_siiso_10", "group_holdout") or {}
    static4 = _metric_lookup(metrics, "static_siiso_4", "group_holdout") or {}
    dl = _metric_lookup(metrics, "MemoryPairNet", "group_holdout") or {}
    selected_group6 = selected_df[
        (selected_df.get("model", "") == "direct_physical_siiso_6") & (selected_df.get("split", "") == "group_holdout")
    ].copy()
    top_terms = []
    for _, row in selected_group6.sort_values("rank").head(10).iterrows():
        item = {
            "rank": int(row["rank"]) if pd.notna(row.get("rank")) else None,
            "name": str(row.get("name", "")),
            "group": str(row.get("group", "")),
            "formula": str(row.get("formula", "")),
            "interpretation": str(row.get("interpretation", "")),
        }
        if "coefficient" in row and pd.notna(row["coefficient"]):
            item["coefficient"] = _compact_number(float(row["coefficient"]))
        top_terms.append(item)
    return [
        {
            "figure_id": "sisso_correlation_matrix",
            "title": "SISSO 入选特征相关性矩阵",
            "chart_type": "correlation_matrix",
            "axes": {"x": "入选特征与目标量", "y": "入选特征与目标量"},
            "key_values": {"selected_group_holdout_terms": top_terms, "feature_library_size": int(len(feature_df))},
            "ai_readable_summary": "该图对应第四章正式 SISSO 输出的相关性诊断。文本摘要列出了整轨迹六项主验证公式的入选特征、所属物理家族和解释。",
            "interpretation": "若入选项覆盖理论主干、短时历史和条件调制，说明公式搜索没有停留在单一静态距离项上。",
            "limits": "预置场景这里使用正式结果表格摘要图像含义，AI 不读取 PNG 像素。",
        },
        {
            "figure_id": "sisso_search_path",
            "title": "SISSO 公式搜索路径",
            "chart_type": "sparse_search_path",
            "axes": {"x": "稀疏项数", "y": "训练/验证表现"},
            "key_values": {"group6_formula": group6.get("formula"), "group10_formula": group10.get("formula"), "selected_terms": top_terms},
            "ai_readable_summary": "该图说明显式公式由候选特征库经稀疏筛选得到。文本摘要保留了最终六项和十项公式，以及主验证公式的入选项顺序。",
            "interpretation": "六项公式承担结构解释，十项公式用于检查同类结构在更宽公式容量下是否稳定。",
            "limits": "搜索路径受候选库、划分方式和稀疏项数约束，不应解释为唯一公式。",
        },
        {
            "figure_id": "prediction_scatter",
            "title": "SISSO 预测-真实散点与残差",
            "chart_type": "prediction_scatter_and_residual",
            "axes": {"x": "真实 v_app", "y": "预测 v_app / 残差"},
            "key_values": {
                "group6": _compact_metric_row(group6),
                "group10": _compact_metric_row(group10),
                "static4": _compact_metric_row(static4),
                "memory_pair_net": _compact_metric_row(dl),
            },
            "ai_readable_summary": "该图比较正式二体毛细训练中 SISSO 主验证公式、稳定性公式、静态控制和深度学习补充模型的预测表现。",
            "interpretation": "SISSO 与深度学习若均显著优于静态控制，说明短时历史和条件调制对二体接近速度有必要贡献。",
            "limits": "预测散点和残差是模型有效性的证据，不等同于唯一微观力律恢复。",
        },
        {
            "figure_id": "dl_identification",
            "title": "深度学习闭包识别",
            "chart_type": "deep_learning_diagnostic",
            "axes": {"x": "测试样本或物理变量", "y": "预测/敏感性/残差"},
            "key_values": {"memory_pair_net": _compact_metric_row(dl)},
            "ai_readable_summary": "该图用于说明深度学习记忆模型在同一二体目标上的补充拟合能力。文本摘要保留其训练和测试 R^2。",
            "interpretation": "深度学习模型提供非线性记忆闭包方向的对照，帮助判断显式公式是否已经抓住主要结构。",
            "limits": "深度学习结果主要作为补充验证，不替代显式公式的物理解释。",
        },
        {
            "figure_id": "ideal_residual",
            "title": "理论嵌入残差模型",
            "chart_type": "theory_embedded_residual",
            "axes": {"x": "理论主干或距离变量", "y": "残差修正"},
            "key_values": {
                "residual_after_k1": _compact_metric_row(_metric_lookup(metrics, "residual_after_k1_siiso_6", "group_holdout") or {}),
                "residual_after_exp_sqrt": _compact_metric_row(
                    _metric_lookup(metrics, "residual_after_exp_sqrt_siiso_6", "group_holdout") or {}
                ),
            },
            "ai_readable_summary": "该图展示先嵌入毛细理论主干后，再用稀疏残差项补偿历史和条件效应的结果。",
            "interpretation": "如果理论嵌入残差模型仍保持较高 R^2，说明理论主干与数据驱动修正可以形成互补闭环。",
            "limits": "残差模型说明理论主干可被有效修正，不表示所有多体或接触后过程都适用。",
        },
    ]


def _build_training_result_ai_context(result: dict[str, Any]) -> dict[str, Any]:
    metrics = [_compact_metric_row(dict(row)) for row in result.get("metrics", [])]
    formulas = [
        {
            "name": item.get("name"),
            "formula": item.get("formula"),
            "selected_terms": item.get("selected", []),
        }
        for item in result.get("formulas", [])
    ]
    selected_terms_raw = [dict(row) for row in result.get("selected_terms", [])]
    selected_terms = [_compact_selected_term(row) for row in selected_terms_raw[:60]]
    omitted_terms = max(len(selected_terms_raw) - len(selected_terms), 0)
    figure_text_summaries = result.get("figure_text_summaries", [])
    figures = []
    summary_by_id = {str(item.get("figure_id", "")): item for item in figure_text_summaries if isinstance(item, dict)}
    for item in result.get("artifacts", {}).get("figures", []):
        summary = _figure_summary(dict(item))
        if summary["id"] in summary_by_id:
            summary["text_summary"] = summary_by_id[summary["id"]]
        figures.append(summary)
    return {
        "scenario": result.get("scenario"),
        "target": result.get("target"),
        "source": result.get("source", "local_training"),
        "sample_count": result.get("sample_count"),
        "feature_count": result.get("feature_count"),
        "split_summary": result.get("split_summary", {}),
        "metrics": metrics,
        "formulas": formulas,
        "selected_terms": selected_terms,
        "omitted_selected_term_count": omitted_terms,
        "figures": figures,
        "figure_text_summaries": figure_text_summaries,
        "boundaries": [
            "上下文只包含训练结果摘要、公式、入选项、图表标题和指标，不包含完整 CSV 或原始轨迹坐标。",
            "AI 不能读取 PNG 像素；解释图像时必须依据 figure_text_summaries，不要臆测图中未列出的视觉细节。",
            "结论限定在二体毛细接触前训练窗口；不要外推到接触后粘连、多体网络或任意物理体系。",
            "可以解释模型关系和证据强弱，但不要声称恢复了唯一微观力律。",
            "AI 只做教学解读和结果说明，不生成可执行代码。",
        ],
    }


def _call_chat_completion(
    *,
    endpoint: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    thinking_enabled: bool,
    reasoning_effort: str,
    temperature: float = 0.18,
) -> dict[str, Any]:
    if not api_key.strip():
        return {"ok": False, "error": {"code": "MISSING_API_KEY", "message": "请提供 API key。"}}
    target = endpoint.strip().rstrip("/")
    if not target.endswith("/chat/completions"):
        target = f"{target}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model.strip() or "deepseek-v4-pro",
        "temperature": temperature,
        "messages": messages,
    }
    if model.strip() == "deepseek-v4-pro":
        payload["thinking"] = {"type": "enabled" if thinking_enabled else "disabled"}
        if thinking_enabled:
            payload["reasoning_effort"] = reasoning_effort or "high"

    data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    parsed: dict[str, Any] | None = None
    last_error = ""
    for attempt in range(3):
        http_request = urllib.request.Request(
            target,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Authorization": f"Bearer {api_key.strip()}",
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        try:
            with urllib.request.urlopen(http_request, timeout=120) as response:
                chunks: list[bytes] = []
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                raw = b"".join(chunks).decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return {
                "ok": False,
                "error": {
                    "code": "AI_HTTP_ERROR",
                    "message": f"AI 接口返回 {exc.code}: {body[:500]}",
                },
            }
        except (http.client.IncompleteRead, TimeoutError, ConnectionResetError, urllib.error.URLError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < 2:
                time.sleep(1.2 * (attempt + 1))
                continue
            return {
                "ok": False,
                "error": {
                    "code": "AI_NETWORK_INCOMPLETE",
                    "message": f"AI 响应在读取过程中中断，已自动重试 {attempt + 1} 次仍失败：{last_error}",
                },
            }
        except Exception as exc:
            return {"ok": False, "error": {"code": "AI_REQUEST_FAILED", "message": str(exc)}}
    if parsed is None:
        return {"ok": False, "error": {"code": "AI_EMPTY_RESPONSE", "message": "AI 接口没有返回可解析内容。"}}
    content = parsed.get("choices", [{}])[0].get("message", {}).get("content", "")
    reasoning = parsed.get("choices", [{}])[0].get("message", {}).get("reasoning_content", "")
    usage = parsed.get("usage", {})
    return {"ok": True, "content": content, "reasoning_content": reasoning, "usage": usage, "model": model}


@dataclass
class SearchResult:
    model_name: str
    split: str
    candidate_count: int
    selected: list[str]
    intercept: float
    coefficients: dict[str, float]
    train_r2: float
    test_r2: float
    test_mae: float
    test_rmse: float
    y_test: np.ndarray
    y_pred: np.ndarray
    path: list[dict[str, Any]]


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _now_ms() -> int:
    return int(time.time() * 1000)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{_now_ms()}_{uuid.uuid4().hex[:6]}"


def _read_preset_pair_samples() -> pd.DataFrame:
    path = CAPILLARY_TABLES / "radial_pair_training_samples.csv"
    df = pd.read_csv(path)
    samples = pd.DataFrame(
        {
            "trajectory_id": df["file_id"].astype(str),
            "condition": df.get("condition", "unknown").astype(str),
            "frame": pd.to_numeric(df.get("frame"), errors="coerce"),
            "t": pd.to_numeric(df["t_s"], errors="coerce"),
            "r": pd.to_numeric(df["distance_mm"], errors="coerce"),
            "v_app": pd.to_numeric(df["approach_speed_mm_s"], errors="coerce"),
        }
    )
    samples = samples.replace([np.inf, -np.inf], np.nan).dropna(subset=["trajectory_id", "t", "r", "v_app"])
    samples = samples.sort_values(["trajectory_id", "t"]).reset_index(drop=True)
    return samples


def _pick_column(columns: list[str], aliases: list[str]) -> str | None:
    lower = {col.lower(): col for col in columns}
    for alias in aliases:
        if alias.lower() in lower:
            return lower[alias.lower()]
    return None


def _parse_uploaded_csv(csv_text: str, fps: float | None, unit: str | None) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, str]]]:
    raw = pd.read_csv(io.StringIO(csv_text))
    columns = list(raw.columns)
    flags: list[dict[str, str]] = []

    direct_distance = _pick_column(columns, ["distance_mm", "distance", "r", "pair_distance"])
    direct_target = _pick_column(columns, ["approach_speed_mm_s", "v_app", "approach_speed"])
    traj_col = _pick_column(columns, ["trajectory_id", "file_id", "trial_id", "track_id"])
    condition_col = _pick_column(columns, ["condition", "protocol", "case"])
    time_col = _pick_column(columns, ["t", "t_s", "time", "time_s"])
    frame_col = _pick_column(columns, ["frame", "frame_id"])

    if direct_distance and direct_target:
        samples = pd.DataFrame(
            {
                "trajectory_id": raw[traj_col].astype(str) if traj_col else "uploaded_single",
                "condition": raw[condition_col].astype(str) if condition_col else "uploaded",
                "frame": pd.to_numeric(raw[frame_col], errors="coerce") if frame_col else np.arange(len(raw)),
                "t": pd.to_numeric(raw[time_col], errors="coerce")
                if time_col
                else pd.to_numeric(raw[frame_col], errors="coerce") / float(fps or 60.0),
                "r": pd.to_numeric(raw[direct_distance], errors="coerce"),
                "v_app": pd.to_numeric(raw[direct_target], errors="coerce"),
            }
        )
        samples = samples.replace([np.inf, -np.inf], np.nan).dropna(subset=["t", "r", "v_app"])
        samples = samples.sort_values(["trajectory_id", "t"]).reset_index(drop=True)
        profile_extra = {
            "input_mode": "pair_distance_table",
            "can_construct_pair_distance": True,
            "can_construct_approach_speed": True,
        }
        return samples, profile_extra, flags

    particle_col = _pick_column(columns, ["particle_id", "id", "object_id", "puck_id"])
    x_col = _pick_column(columns, ["x", "x_mm", "x_px"])
    y_col = _pick_column(columns, ["y", "y_mm", "y_px"])

    missing: list[str] = []
    if particle_col is None:
        missing.append("particle_id")
    if x_col is None:
        missing.append("x")
    if y_col is None:
        missing.append("y")
    if time_col is None and frame_col is None:
        missing.append("frame_or_t")
    if missing:
        raise ValueError(f"缺少必要字段：{', '.join(missing)}")

    if traj_col is None:
        flags.append({"level": "warning", "message": "缺少 trajectory_id，只能做单轨迹演示，不能做严格整轨迹留出。"})
    work = pd.DataFrame(
        {
            "trajectory_id": raw[traj_col].astype(str) if traj_col else "uploaded_single",
            "condition": raw[condition_col].astype(str) if condition_col else "uploaded",
            "frame": pd.to_numeric(raw[frame_col], errors="coerce") if frame_col else np.nan,
            "t": pd.to_numeric(raw[time_col], errors="coerce")
            if time_col
            else pd.to_numeric(raw[frame_col], errors="coerce") / float(fps or 60.0),
            "particle_id": raw[particle_col].astype(str),
            "x": pd.to_numeric(raw[x_col], errors="coerce"),
            "y": pd.to_numeric(raw[y_col], errors="coerce"),
        }
    )
    work = work.dropna(subset=["t", "x", "y"])
    rows: list[dict[str, Any]] = []
    for (trajectory_id, t_value), group in work.groupby(["trajectory_id", "t"], sort=True):
        group = group.drop_duplicates("particle_id").sort_values("particle_id")
        if len(group) < 2:
            continue
        p0 = group.iloc[0]
        p1 = group.iloc[1]
        r = math.hypot(float(p0["x"] - p1["x"]), float(p0["y"] - p1["y"]))
        rows.append(
            {
                "trajectory_id": str(trajectory_id),
                "condition": str(p0["condition"]),
                "frame": p0["frame"],
                "t": float(t_value),
                "r": r,
            }
        )
    pair_df = pd.DataFrame(rows)
    if pair_df.empty:
        raise ValueError("未能从上传 CSV 中构造二体距离，请检查每个时刻是否有两个粒子。")

    samples_parts: list[pd.DataFrame] = []
    for _, group in pair_df.groupby("trajectory_id", sort=False):
        group = group.sort_values("t").drop_duplicates("t").copy()
        if len(group) < 8:
            continue
        group["r_smooth"] = group["r"].rolling(5, center=True, min_periods=1).median()
        t_values = group["t"].to_numpy(dtype=float)
        r_values = group["r_smooth"].to_numpy(dtype=float)
        if np.unique(t_values).size < 3:
            continue
        drdt = np.gradient(r_values, t_values)
        group["v_app"] = -drdt
        group["r"] = group["r_smooth"]
        samples_parts.append(group[["trajectory_id", "condition", "frame", "t", "r", "v_app"]])

    if not samples_parts:
        raise ValueError("可用二体轨迹太短，无法稳定构造接近速度。")

    samples = pd.concat(samples_parts, ignore_index=True)
    samples = samples.replace([np.inf, -np.inf], np.nan).dropna(subset=["t", "r", "v_app"])
    if len(samples) > 20:
        q_low, q_high = samples["v_app"].quantile([0.01, 0.99])
        samples = samples[(samples["v_app"] >= q_low) & (samples["v_app"] <= q_high)].copy()
    samples = samples.sort_values(["trajectory_id", "t"]).reset_index(drop=True)
    profile_extra = {
        "input_mode": "long_trajectory_table",
        "can_construct_pair_distance": True,
        "can_construct_approach_speed": True,
        "unit_hint": unit or "unknown",
    }
    return samples, profile_extra, flags


def _make_dataset_profile(source: str, samples: pd.DataFrame, raw_columns: list[str] | None, extra: dict[str, Any]) -> dict[str, Any]:
    traj_count = int(samples["trajectory_id"].nunique()) if "trajectory_id" in samples else 0
    profile = {
        "source": source,
        "n_rows": int(len(samples)),
        "n_trajectories": traj_count,
        "columns": raw_columns or list(samples.columns),
        "core_missing_rate": float(samples[["t", "r", "v_app"]].isna().mean().max()) if len(samples) else 1.0,
        "time_span": [
            float(samples["t"].min()) if len(samples) else None,
            float(samples["t"].max()) if len(samples) else None,
        ],
        "median_dt": _median_dt(samples),
        "can_construct_pair_distance": True,
        "can_construct_approach_speed": True,
        "can_group_holdout": traj_count >= 3,
        "target": "v_app=-dr/dt",
    }
    profile.update(extra)
    return _jsonable(profile)


def _median_dt(samples: pd.DataFrame) -> float | None:
    dts: list[float] = []
    for _, group in samples.groupby("trajectory_id", sort=False):
        values = np.sort(group["t"].dropna().unique())
        if len(values) > 1:
            dts.extend(np.diff(values).tolist())
    if not dts:
        return None
    return float(np.median(dts))


def default_plan(dataset_id: str, user_note: str = "") -> dict[str, Any]:
    return {
        "dataset_type": "trajectory_long_table_or_pair_distance_table",
        "physical_scenario": "capillary_pair_approach",
        "target_plan": {
            "target_name": "v_app",
            "construction": "pair_distance_to_approach_speed",
            "formula": "v_app(t) = - d r(t) / dt",
            "preprocessing": {
                "smooth_position": True,
                "smooth_window": 5,
                "jump_filter": "local_quantile",
                "precontact_only": True,
            },
        },
        "feature_plan": [
            {"family": "current_distance", "physical_meaning": "当前距离和静态距离律候选"},
            {"family": "ideal_capillary_backbone", "physical_meaning": "K1 主干和 exp(-r/l)/sqrt(r) 渐近项"},
            {"family": "memory_distance", "physical_meaning": "距离历史与最近接近趋势"},
            {"family": "memory_speed", "physical_meaning": "速度滞后、松弛和非平稳性"},
            {"family": "condition_modulation", "physical_meaning": "初始条件和窗口阶段调制"},
        ],
        "split_plan": {
            "default": "group_holdout",
            "group_by": "trajectory_id",
            "explanation_split": "random",
            "reason": "整轨迹留出用于泛化验证，随机划分用于公式结构解释。",
        },
        "model_plan": {
            "deep_learning": {"enabled": True, "model": "MemoryPairNet-lightweight-MLP"},
            "sisso": {"enabled": True, "method": "SISSOStyleForwardSparseSearch", "max_terms": [6, 10]},
        },
        "warnings": [
            "第一版训练闭环限定为二体毛细接触前体系。",
            "随机划分只作为结构解释，不作为主泛化证据。",
            "AI 方案只选择内置目标构造器和特征算符库，不生成可执行代码。",
        ],
        "user_physics_note": user_note,
        "dataset_id": dataset_id,
    }


def _condition_flag(series: pd.Series) -> np.ndarray:
    text = series.astype(str).str.lower()
    if text.str.contains("35").any():
        return text.str.contains("35").astype(float).to_numpy()
    codes, _ = pd.factorize(text)
    return (codes > 0).astype(float)


def _safe_k1(values: np.ndarray) -> np.ndarray:
    x = np.maximum(values, 1e-4)
    if scipy_k1 is not None:
        out = scipy_k1(x)
        return np.nan_to_num(out, nan=0.0, posinf=np.nanmax(out[np.isfinite(out)]) if np.isfinite(out).any() else 0.0)
    return np.exp(-x) / np.sqrt(np.maximum(x, 1e-4))


def build_feature_table(samples: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, str]], list[str]]:
    df = samples.copy()
    df = df.sort_values(["trajectory_id", "t"]).reset_index(drop=True)
    df["condition_d35"] = _condition_flag(df["condition"])
    df["phase"] = 0.0
    for _, idx in df.groupby("trajectory_id").groups.items():
        order = np.arange(len(idx), dtype=float)
        df.loc[idx, "phase"] = order / max(len(idx) - 1, 1)

    meta: dict[str, dict[str, str]] = {}

    def add(name: str, values: Any, group: str, formula: str, interpretation: str) -> None:
        df[name] = values
        meta[name] = {"group": group, "formula": formula, "interpretation": interpretation}

    r = np.maximum(df["r"].to_numpy(dtype=float), 1e-4)
    add("condition_d35", df["condition_d35"], "condition", "c_d35", "condition flag for larger initial distance trials")
    add("phase", df["phase"], "condition", "phase", "normalized phase inside the stable window")
    add("condition_x_phase", df["condition_d35"] * df["phase"], "condition", "c_d35 * phase", "condition-dependent window phase")
    add("r", r, "current_distance", "r", "current pair distance")
    add("inv_r", 1.0 / r, "current_distance", "1/r", "inverse distance branch")
    add("inv_r2", 1.0 / (r**2), "current_distance", "1/r^2", "inverse-square static branch")
    add("sqrt_r", np.sqrt(r), "current_distance", "sqrt(r)", "distance scale branch")
    add("log_r", np.log(r), "current_distance", "log(r)", "slow distance trend branch")

    lengths = [4.0, 5.5, 9.0, 12.0, 16.0, 40.0, 60.0]
    for length in lengths:
        tag = str(length).replace(".", "p")
        k1_values = _safe_k1(r / length)
        exp_values = np.exp(-r / length) / np.sqrt(r)
        add(f"k1_l{tag}", k1_values, "ideal_k1", f"K1(r/{length:g})", "capillary K1 backbone")
        add(
            f"cond_x_k1_l{tag}",
            df["condition_d35"] * k1_values,
            "ideal_k1_condition",
            f"c_d35 * K1(r/{length:g})",
            "condition-modulated K1 branch",
        )
        add(
            f"exp_sqrt_l{tag}",
            exp_values,
            "ideal_exp_sqrt",
            f"exp(-r/{length:g})/sqrt(r)",
            "large-distance asymptotic of K1",
        )
        add(
            f"cond_x_exp_sqrt_l{tag}",
            df["condition_d35"] * exp_values,
            "ideal_exp_sqrt_condition",
            f"c_d35 * exp(-r/{length:g})/sqrt(r)",
            "condition-modulated asymptotic K1 branch",
        )

    grouped = df.groupby("trajectory_id", sort=False)
    df["prev_speed_lag1"] = grouped["v_app"].shift(1)
    df["prev_speed_lag3"] = grouped["v_app"].shift(3)
    df["prev_speed_lag7"] = grouped["v_app"].shift(7)
    df["prev_speed_mean"] = grouped["v_app"].shift(1).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    df["prev_speed_std"] = grouped["v_app"].shift(1).rolling(5, min_periods=2).std().reset_index(level=0, drop=True)
    df["prev_speed_slope"] = df["prev_speed_lag1"] - df["prev_speed_lag7"]
    df["r_lag1"] = grouped["r"].shift(1)
    df["r_lag2"] = grouped["r"].shift(2)
    df["r_lag4"] = grouped["r"].shift(4)
    df["r_lag8"] = grouped["r"].shift(8)
    dt = grouped["t"].diff().replace(0, np.nan)
    df["dr_last_speed"] = -(df["r"] - df["r_lag1"]) / dt
    df["approach_from_r_lag1"] = df["dr_last_speed"]
    df["approach_from_r_lag2"] = -(df["r"] - df["r_lag2"]) / (grouped["t"].diff(2).replace(0, np.nan))
    df["approach_from_r_lag4"] = -(df["r"] - df["r_lag4"]) / (grouped["t"].diff(4).replace(0, np.nan))
    df["dr_mean_speed"] = (df[["approach_from_r_lag1", "approach_from_r_lag2", "approach_from_r_lag4"]]).mean(axis=1)

    historical_terms = [
        ("r_lag1", "memory_distance", "r(t-dt)", "one-step distance history"),
        ("r_lag2", "memory_distance", "r(t-2dt)", "two-step distance history"),
        ("r_lag4", "memory_distance", "r(t-4dt)", "four-step distance history"),
        ("r_lag8", "memory_distance", "r(t-8dt)", "longer distance history"),
        ("dr_last_speed", "memory_distance", "-[r(t)-r(t-dt)]/dt", "one-step distance-derived approach speed"),
        ("approach_from_r_lag1", "memory_distance", "-[r(t)-r(t-dt)]/dt", "recent approach trend"),
        ("approach_from_r_lag2", "memory_distance", "-[r(t)-r(t-2dt)]/(2dt)", "two-step approach trend"),
        ("approach_from_r_lag4", "memory_distance", "-[r(t)-r(t-4dt)]/(4dt)", "four-step approach trend"),
        ("dr_mean_speed", "memory_distance", "mean recent approach speeds", "local mean approach trend"),
        ("prev_speed_lag1", "memory_speed", "v_app(t-dt)", "previous approach speed"),
        ("prev_speed_lag3", "memory_speed", "v_app(t-3dt)", "lagged approach speed"),
        ("prev_speed_lag7", "memory_speed", "v_app(t-7dt)", "longer lagged approach speed"),
        ("prev_speed_mean", "memory_speed", "<v_app>_past", "recent mean approach speed"),
        ("prev_speed_std", "memory_speed", "std(v_app)_past", "unsteadiness of recent approach"),
        ("prev_speed_slope", "memory_speed", "v_app(t-dt)-v_app(t-7dt)", "recent relaxation or acceleration proxy"),
    ]
    for name, group, formula, interpretation in historical_terms:
        meta[name] = {"group": group, "formula": formula, "interpretation": interpretation}

    add(
        "condition_x_prev_mean",
        df["condition_d35"] * df["prev_speed_mean"],
        "condition_memory",
        "c_d35 * <v_app>_past",
        "condition-dependent memory amplitude",
    )
    add(
        "condition_x_prev_lag1",
        df["condition_d35"] * df["prev_speed_lag1"],
        "condition_memory",
        "c_d35 * v_app(t-dt)",
        "condition-dependent recent speed",
    )
    add(
        "condition_x_dr_last_speed",
        df["condition_d35"] * df["dr_last_speed"],
        "condition_memory",
        "c_d35 * dr_last_speed",
        "condition-modulated distance derivative",
    )
    add(
        "phase_x_prev_mean",
        df["phase"] * df["prev_speed_mean"],
        "condition_memory",
        "phase * <v_app>_past",
        "window phase modulated memory",
    )

    for length in [5.5, 12.0, 40.0]:
        tag = str(length).replace(".", "p")
        add(
            f"k1_l{tag}_x_prev_mean",
            df[f"k1_l{tag}"] * df["prev_speed_mean"],
            "ideal_memory_interaction",
            f"K1(r/{length:g}) * <v_app>_past",
            "state-dependent mobility: K1 law modulated by memory",
        )
        add(
            f"exp_sqrt_l{tag}_x_prev_mean",
            df[f"exp_sqrt_l{tag}"] * df["prev_speed_mean"],
            "ideal_memory_interaction",
            f"exp(-r/{length:g})/sqrt(r) * <v_app>_past",
            "asymptotic K1 law modulated by memory",
        )
        add(
            f"exp_sqrt_l{tag}_x_r_lag4",
            df[f"exp_sqrt_l{tag}"] * df["r_lag4"],
            "ideal_memory_interaction",
            f"exp(-r/{length:g})/sqrt(r) * r(t-4dt)",
            "theory backbone with distance history",
        )

    add("phase_x_r", df["phase"] * df["r"], "condition_modulation", "phase * r", "phase-dependent distance trend")
    add("condition_x_r", df["condition_d35"] * df["r"], "condition_modulation", "c_d35 * r", "condition-dependent distance scale")
    add("condition_x_inv_r", df["condition_d35"] / r, "condition_modulation", "c_d35 / r", "condition-dependent inverse distance")
    add("phase_x_inv_r", df["phase"] / r, "condition_modulation", "phase / r", "phase-dependent inverse distance")
    add("r_lag1_x_phase", df["r_lag1"] * df["phase"], "condition_modulation", "r(t-dt) * phase", "history-distance phase coupling")

    feature_names = list(meta.keys())
    clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["v_app", *feature_names]).reset_index(drop=True)
    return clean, meta, feature_names


def make_splits(features_df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    n = len(features_df)
    indices = np.arange(n)
    groups = features_df["trajectory_id"].astype(str).to_numpy()
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if np.unique(groups).size >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=21)
        train_idx, test_idx = next(splitter.split(indices, groups=groups))
        splits["group_holdout"] = (train_idx, test_idx)
    else:
        train_idx, test_idx = train_test_split(indices, test_size=0.25, random_state=21)
        splits["group_holdout"] = (np.array(train_idx), np.array(test_idx))
    train_idx, test_idx = train_test_split(indices, test_size=0.25, random_state=7)
    splits["random"] = (np.array(train_idx), np.array(test_idx))
    return splits


def fit_scaled_linear(
    X: pd.DataFrame, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, selected: list[str]
) -> tuple[float, dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X.iloc[train_idx][selected])
    X_test = scaler.transform(X.iloc[test_idx][selected])
    model = LinearRegression()
    model.fit(X_train, y[train_idx])
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)
    raw_coefs = model.coef_ / scaler.scale_
    raw_intercept = float(model.intercept_ - np.sum(model.coef_ * scaler.mean_ / scaler.scale_))
    return raw_intercept, {name: float(coef) for name, coef in zip(selected, raw_coefs)}, pred_train, pred_test, model.coef_


def forward_sparse_search(
    model_name: str,
    split_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    candidate_features: list[str],
    max_terms: int,
) -> SearchResult:
    valid = []
    for feature in candidate_features:
        values = X.iloc[train_idx][feature].to_numpy(dtype=float)
        if np.nanstd(values) > 1e-12:
            valid.append(feature)
    candidate_features = valid
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X.iloc[train_idx][candidate_features])
    X_all_scaled = scaler.transform(X[candidate_features])
    y_train = y[train_idx]
    selected: list[str] = []
    remaining = candidate_features.copy()
    path: list[dict[str, Any]] = []
    for step in range(max_terms):
        best_feature = None
        best_score = -np.inf
        for feature in remaining:
            trial = selected + [feature]
            cols = [candidate_features.index(name) for name in trial]
            model = LinearRegression()
            model.fit(X_train_scaled[:, cols], y_train)
            pred = model.predict(X_train_scaled[:, cols])
            score = r2_score(y_train, pred)
            if score > best_score:
                best_score = score
                best_feature = feature
        if best_feature is None:
            break
        selected.append(best_feature)
        remaining.remove(best_feature)
        path.append({"step": step + 1, "term": best_feature, "train_r2": float(best_score)})

    intercept, coefficients, pred_train, pred_test, _ = fit_scaled_linear(X, y, train_idx, test_idx, selected)
    test_y = y[test_idx]
    return SearchResult(
        model_name=model_name,
        split=split_name,
        candidate_count=len(candidate_features),
        selected=selected,
        intercept=intercept,
        coefficients=coefficients,
        train_r2=float(r2_score(y[train_idx], pred_train)),
        test_r2=float(r2_score(test_y, pred_test)),
        test_mae=float(mean_absolute_error(test_y, pred_test)),
        test_rmse=float(np.sqrt(np.mean((test_y - pred_test) ** 2))),
        y_test=test_y,
        y_pred=pred_test,
        path=path,
    )


def formula_text(result: SearchResult, max_terms: int | None = None) -> str:
    terms = result.selected if max_terms is None else result.selected[:max_terms]
    pieces = [f"v_app = {result.intercept:.6g}"]
    for term in terms:
        coef = result.coefficients[term]
        sign = "+" if coef >= 0 else "-"
        pieces.append(f" {sign} {abs(coef):.6g} * {term}")
    return "".join(pieces)


def result_to_metric(result: SearchResult, role: str) -> dict[str, Any]:
    return {
        "model": result.model_name,
        "split": result.split,
        "role": role,
        "candidate_count": result.candidate_count,
        "selected_count": len(result.selected),
        "train_r2": result.train_r2,
        "test_r2": result.test_r2,
        "test_mae": result.test_mae,
        "test_rmse": result.test_rmse,
        "formula": formula_text(result),
    }


def train_mlp(
    features_df: pd.DataFrame,
    feature_names: list[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    preferred = [
        name
        for name in [
            "r",
            "phase",
            "condition_d35",
            "approach_from_r_lag1",
            "approach_from_r_lag2",
            "prev_speed_lag1",
            "prev_speed_lag3",
            "prev_speed_mean",
            "prev_speed_std",
            "prev_speed_slope",
            "condition_x_prev_mean",
            "phase_x_prev_mean",
            "exp_sqrt_l40p0",
            "k1_l5p5_x_prev_mean",
        ]
        if name in feature_names
    ]
    X = features_df[preferred].to_numpy(dtype=float)
    y = features_df["v_app"].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])
    model = MLPRegressor(
        hidden_layer_sizes=(48, 24),
        activation="relu",
        alpha=1e-4,
        learning_rate_init=0.002,
        max_iter=600,
        early_stopping=True,
        validation_fraction=0.18,
        random_state=11,
    )
    model.fit(X_train, y[train_idx])
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)
    return {
        "model": "MemoryPairNet-lightweight-MLP",
        "split": "group_holdout",
        "role": "深度学习补充验证",
        "train_r2": float(r2_score(y[train_idx], pred_train)),
        "test_r2": float(r2_score(y[test_idx], pred_test)),
        "test_mae": float(mean_absolute_error(y[test_idx], pred_test)),
        "test_rmse": float(np.sqrt(np.mean((y[test_idx] - pred_test) ** 2))),
        "y_test": y[test_idx],
        "y_pred": pred_test,
        "loss_curve": [float(item) for item in getattr(model, "loss_curve_", [])],
        "features": preferred,
    }


def _set_matplotlib_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150


def plot_correlation_matrix(path: Path, features_df: pd.DataFrame, selected: list[str]) -> None:
    _set_matplotlib_style()
    cols = selected + ["v_app"]
    corr = features_df[cols].corr().fillna(0.0)
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7, color="#101827")
    ax.set_title("SISSO 入选算符与目标量相关性矩阵")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_search_path(path: Path, results: list[SearchResult]) -> None:
    _set_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for result in results:
        steps = [item["step"] for item in result.path]
        scores = [item["train_r2"] for item in result.path]
        axes[0].plot(steps, scores, marker="o", label=f"{result.model_name} / {result.split}")
    axes[0].set_xlabel("稀疏项数")
    axes[0].set_ylabel("训练集 R²")
    axes[0].set_title("前向稀疏搜索路径")
    axes[0].legend(fontsize=8)
    best = results[0]
    names = best.selected
    values = [best.coefficients[name] for name in names]
    colors = ["#2f6fed" if value >= 0 else "#d35f5f" for value in values]
    axes[1].barh(range(len(names)), values, color=colors)
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels(names, fontsize=8)
    axes[1].axvline(0, color="#334155", linewidth=0.8)
    axes[1].set_title("最终六项公式系数")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_prediction_scatter(path: Path, sisso: SearchResult, mlp: dict[str, Any]) -> None:
    _set_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    panels = [
        ("SISSO-style 六项公式", sisso.y_test, sisso.y_pred, sisso.test_r2),
        ("MemoryPairNet-lightweight", mlp["y_test"], mlp["y_pred"], mlp["test_r2"]),
    ]
    for ax, (title, y_true, y_pred, score) in zip(axes, panels):
        ax.scatter(y_true, y_pred, s=18, alpha=0.66, edgecolor="none", color="#315ed8")
        low = float(min(np.min(y_true), np.min(y_pred)))
        high = float(max(np.max(y_true), np.max(y_pred)))
        ax.plot([low, high], [low, high], color="#b91c1c", linewidth=1.2)
        ax.set_xlabel("真实 v_app")
        ax.set_ylabel("预测 v_app")
        ax.set_title(f"{title}\n测试 R²={score:.4f}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_residuals(path: Path, sisso: SearchResult, mlp: dict[str, Any]) -> None:
    _set_matplotlib_style()
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.hist(sisso.y_pred - sisso.y_test, bins=28, alpha=0.64, label="SISSO-style", color="#2f6fed")
    ax.hist(mlp["y_pred"] - mlp["y_test"], bins=28, alpha=0.48, label="MemoryPairNet", color="#f59e0b")
    ax.axvline(0, color="#111827", linewidth=1.0)
    ax.set_title("测试集残差分布")
    ax.set_xlabel("预测值 - 真实值")
    ax.set_ylabel("样本数")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loss(path: Path, mlp: dict[str, Any]) -> None:
    _set_matplotlib_style()
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    losses = mlp.get("loss_curve") or []
    if losses:
        ax.plot(np.arange(1, len(losses) + 1), losses, color="#2f6fed", linewidth=1.8)
    ax.set_title("深度学习训练 loss 曲线")
    ax.set_xlabel("迭代轮次")
    ax.set_ylabel("loss")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_training_job(job_id: str) -> None:
    job = JOBS[job_id]
    try:
        job["status"] = "building_features"
        job["progress"] = 0.12
        dataset = DATASETS[job["dataset_id"]]
        samples = dataset["samples"].copy()
        features_df, meta, feature_names = build_feature_table(samples)
        if len(features_df) < 40:
            raise ValueError("可用于训练的样本过少，无法稳定划分训练集和测试集。")

        job["status"] = "splitting"
        job["progress"] = 0.24
        splits = make_splits(features_df)
        group_train, group_test = splits["group_holdout"]
        random_train, random_test = splits["random"]
        X = features_df[feature_names]
        y = features_df["v_app"].to_numpy(dtype=float)

        job["status"] = "training_dl"
        job["progress"] = 0.42
        mlp = train_mlp(features_df, feature_names, group_train, group_test)

        job["status"] = "training_sisso"
        job["progress"] = 0.62
        all_features = feature_names
        random6 = forward_sparse_search("direct_physical_siiso_6", "random", X, y, random_train, random_test, all_features, 6)
        group6 = forward_sparse_search("direct_physical_siiso_6", "group_holdout", X, y, group_train, group_test, all_features, 6)
        group10 = forward_sparse_search("direct_physical_siiso_10", "group_holdout", X, y, group_train, group_test, all_features, 10)
        no_near = [
            name
            for name in all_features
            if name not in {"approach_from_r_lag1", "approach_from_r_lag2", "dr_last_speed"}
        ]
        no_near8 = forward_sparse_search("direct_no_near_derivative_siiso_8", "group_holdout", X, y, group_train, group_test, no_near, 8)
        distance_history_groups = {
            "condition",
            "condition_modulation",
            "current_distance",
            "ideal_k1",
            "ideal_k1_condition",
            "ideal_exp_sqrt",
            "ideal_exp_sqrt_condition",
            "memory_distance",
        }
        distance_only = [name for name in all_features if meta[name]["group"] in distance_history_groups]
        distance8 = forward_sparse_search("direct_distance_history_only_siiso_8", "group_holdout", X, y, group_train, group_test, distance_only, 8)
        static_groups = {
            "condition",
            "condition_modulation",
            "current_distance",
            "ideal_k1",
            "ideal_k1_condition",
            "ideal_exp_sqrt",
            "ideal_exp_sqrt_condition",
        }
        static_only = [name for name in all_features if meta[name]["group"] in static_groups]
        static4 = forward_sparse_search("static_siiso_4", "group_holdout", X, y, group_train, group_test, static_only, 4)
        sisso_results = [random6, group6, group10, no_near8, distance8, static4]

        job["status"] = "plotting"
        job["progress"] = 0.82
        job_dir = JOBS_ROOT / job_id
        fig_dir = job_dir / "figures"
        table_dir = job_dir / "tables"
        report_dir = job_dir / "reports"
        for directory in [fig_dir, table_dir, report_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        plot_correlation_matrix(fig_dir / "sisso_correlation_matrix.png", features_df, group6.selected)
        plot_search_path(fig_dir / "sisso_search_path.png", [group6, group10])
        plot_prediction_scatter(fig_dir / "prediction_scatter.png", group6, mlp)
        plot_residuals(fig_dir / "residual_distribution.png", group6, mlp)
        plot_loss(fig_dir / "dl_loss_curve.png", mlp)

        metrics = [
            result_to_metric(random6, "结构解释"),
            result_to_metric(group6, "泛化验证"),
            result_to_metric(group10, "稳定性补充"),
            result_to_metric(no_near8, "去近导数控制"),
            result_to_metric(distance8, "距离历史控制"),
            result_to_metric(static4, "静态反面对照"),
            {
                "model": mlp["model"],
                "split": mlp["split"],
                "role": mlp["role"],
                "candidate_count": len(mlp["features"]),
                "selected_count": len(mlp["features"]),
                "train_r2": mlp["train_r2"],
                "test_r2": mlp["test_r2"],
                "test_mae": mlp["test_mae"],
                "test_rmse": mlp["test_rmse"],
                "formula": "nonlinear memory closure",
            },
        ]
        pd.DataFrame(metrics).to_csv(table_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
        selected_rows: list[dict[str, Any]] = []
        for result in [random6, group6, group10]:
            for rank, name in enumerate(result.selected, start=1):
                selected_rows.append(
                    {
                        "model": result.model_name,
                        "split": result.split,
                        "rank": rank,
                        "name": name,
                        "group": meta[name]["group"],
                        "formula": meta[name]["formula"],
                        "interpretation": meta[name]["interpretation"],
                        "coefficient": result.coefficients[name],
                        "intercept": result.intercept,
                    }
                )
        pd.DataFrame(selected_rows).to_csv(table_dir / "sisso_selected_terms.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(
            [{"name": name, **meta[name]} for name in feature_names]
        ).to_csv(table_dir / "feature_library.csv", index=False, encoding="utf-8-sig")

        explanation = build_result_explanation(group6, static4, mlp)
        (report_dir / "formula_report.md").write_text(
            "\n".join(
                [
                    "# 二体毛细训练结果摘要",
                    "",
                    f"主验证公式：`{formula_text(group6)}`",
                    "",
                    explanation,
                ]
            ),
            encoding="utf-8",
        )
        figure_text_summaries = build_local_figure_text_summaries(features_df, group6, group10, mlp)
        (report_dir / "figure_text_summaries.json").write_text(
            json.dumps(_jsonable(figure_text_summaries), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        artifacts = {
            "figures": [
                {"id": "sisso_correlation_matrix", "title": "SISSO 入选特征相关性矩阵", "url": f"/artifacts/jobs/{job_id}/figures/sisso_correlation_matrix.png"},
                {"id": "sisso_search_path", "title": "SISSO 搜索路径", "url": f"/artifacts/jobs/{job_id}/figures/sisso_search_path.png"},
                {"id": "prediction_scatter", "title": "预测-真实散点", "url": f"/artifacts/jobs/{job_id}/figures/prediction_scatter.png"},
                {"id": "residual_distribution", "title": "残差分布", "url": f"/artifacts/jobs/{job_id}/figures/residual_distribution.png"},
                {"id": "dl_loss_curve", "title": "深度学习 loss 曲线", "url": f"/artifacts/jobs/{job_id}/figures/dl_loss_curve.png"},
            ],
            "tables": [
                {"id": "metrics_summary", "url": f"/artifacts/jobs/{job_id}/tables/metrics_summary.csv"},
                {"id": "sisso_selected_terms", "url": f"/artifacts/jobs/{job_id}/tables/sisso_selected_terms.csv"},
                {"id": "feature_library", "url": f"/artifacts/jobs/{job_id}/tables/feature_library.csv"},
            ],
            "reports": [
                {"id": "formula_report", "url": f"/artifacts/jobs/{job_id}/reports/formula_report.md"},
                {"id": "figure_text_summaries", "url": f"/artifacts/jobs/{job_id}/reports/figure_text_summaries.json"},
            ],
        }
        manifest = {
            "job_id": job_id,
            "scenario": "capillary_pair_approach",
            "target": "v_app=-dr/dt",
            "sample_count": int(len(features_df)),
            "feature_count": int(len(feature_names)),
            "split_summary": {
                "main_split": "group_holdout",
                "shared_indices": True,
                "train_count": int(len(group_train)),
                "test_count": int(len(group_test)),
                "trajectory_count": int(features_df["trajectory_id"].nunique()),
            },
            "metrics": _jsonable(metrics),
            "formulas": [
                {"name": "随机六项结构解释公式", "formula": formula_text(random6), "selected": random6.selected},
                {"name": "整轨迹六项主验证公式", "formula": formula_text(group6), "selected": group6.selected},
                {"name": "整轨迹十项稳定性公式", "formula": formula_text(group10), "selected": group10.selected},
            ],
            "selected_terms": _jsonable(selected_rows),
            "figure_text_summaries": _jsonable(figure_text_summaries),
            "artifacts": artifacts,
            "teaching_explanation": explanation,
        }
        (job_dir / "result_manifest.json").write_text(json.dumps(_jsonable(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
        job["status"] = "completed"
        job["progress"] = 1.0
        job["result"] = _jsonable(manifest)
        job["log_tail"] = [
            f"完成目标样本 {len(features_df)} 个，候选算符 {len(feature_names)} 个。",
            f"整轨迹六项 SISSO-style R²={group6.test_r2:.6f}。",
            f"MemoryPairNet-lightweight R²={mlp['test_r2']:.6f}。",
        ]
    except Exception as exc:
        job["status"] = "failed"
        job["progress"] = 1.0
        job["error"] = str(exc)
        job["log_tail"] = [f"训练失败：{exc}"]


def build_result_explanation(group6: SearchResult, static4: SearchResult, mlp: dict[str, Any]) -> str:
    terms = "、".join(group6.selected)
    return (
        f"整轨迹六项显式公式在测试集上得到 R²={group6.test_r2:.6f}，"
        f"其入选项为 {terms}。这些项同时覆盖最近距离变化、速度历史和阶段调制，"
        "说明二体毛细接触前过程不能只用当前距离解释。"
        f"静态四项控制的 R²={static4.test_r2:.6f}，用于对照单一静态距离律的局限；"
        f"深度学习记忆模型的 R²={mlp['test_r2']:.6f}，从非线性闭包角度给出同向支持。"
    )


def build_preset_formal_job(job_id: str) -> None:
    job = JOBS[job_id]
    try:
        job["status"] = "summarizing"
        job["progress"] = 0.35
        job_dir = JOBS_ROOT / job_id
        fig_dir = job_dir / "figures"
        table_dir = job_dir / "tables"
        report_dir = job_dir / "reports"
        for directory in [fig_dir, table_dir, report_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        metric_src = CAPILLARY_TABLES / "capillary_siiso_model_metrics.csv"
        selected_src = CAPILLARY_TABLES / "capillary_siiso_selected_terms.csv"
        feature_src = CAPILLARY_TABLES / "capillary_siiso_feature_library.csv"
        dl_src = CAPILLARY_TABLES / "dl_pairnet_metrics.csv"
        metrics_df = pd.read_csv(metric_src)
        selected_df = pd.read_csv(selected_src)
        feature_df = pd.read_csv(feature_src)
        dl_df = pd.read_csv(dl_src)

        role_map = {
            ("direct_physical_siiso_6", "random"): "结构解释",
            ("direct_physical_siiso_6", "group_holdout"): "泛化验证",
            ("direct_physical_siiso_10", "group_holdout"): "稳定性补充",
            ("direct_no_near_derivative_siiso_8", "group_holdout"): "去近导数控制",
            ("direct_distance_history_only_siiso_8", "group_holdout"): "距离历史控制",
            ("static_siiso_4", "group_holdout"): "静态反面对照",
            ("residual_after_k1_siiso_6", "group_holdout"): "理论嵌入残差",
            ("residual_after_exp_sqrt_siiso_6", "group_holdout"): "理论嵌入残差",
        }
        wanted = set(role_map)
        metric_rows: list[dict[str, Any]] = []
        for _, row in metrics_df.iterrows():
            key = (str(row["model"]), str(row["split"]))
            if key not in wanted:
                continue
            metric_rows.append(
                {
                    "model": row["model"],
                    "split": row["split"],
                    "role": role_map[key],
                    "candidate_count": int(row["candidate_count"]),
                    "selected_count": int(row["selected_count"]),
                    "train_r2": float(row["train_r2"]) if pd.notna(row["train_r2"]) else None,
                    "test_r2": float(row["test_r2"]) if pd.notna(row["test_r2"]) else None,
                    "test_mae": float(row["test_mae"]) if pd.notna(row["test_mae"]) else None,
                    "test_rmse": float(row["test_rmse"]) if pd.notna(row["test_rmse"]) else None,
                    "formula": row["formula"],
                }
            )
        dl_match = dl_df[(dl_df["model"] == "MemoryPairNet") & (dl_df["split"] == "group_holdout")]
        if not dl_match.empty:
            row = dl_match.iloc[0]
            metric_rows.append(
                {
                    "model": "MemoryPairNet",
                    "split": "group_holdout",
                    "role": "深度学习补充验证",
                    "candidate_count": None,
                    "selected_count": None,
                    "train_r2": float(row["r2_train"]),
                    "test_r2": float(row["r2_test"]),
                    "test_mae": None,
                    "test_rmse": None,
                    "formula": "nonlinear memory closure",
                }
            )

        metrics_out = pd.DataFrame(metric_rows)
        metrics_out.to_csv(table_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
        selected_df.to_csv(table_dir / "sisso_selected_terms.csv", index=False, encoding="utf-8-sig")
        feature_df.to_csv(table_dir / "feature_library.csv", index=False, encoding="utf-8-sig")

        figure_sources = {
            "sisso_correlation_matrix": SECTION4_FIGURES / "fig4_10_sisso_correlation_matrix_cn.png",
            "sisso_search_path": SECTION4_FIGURES / "fig4_11_sisso_search_path_cn.png",
            "prediction_scatter": SECTION4_FIGURES / "fig4_12_sisso_prediction_scatter_cn.png",
            "dl_identification": SECTION4_FIGURES / "fig4_5_dl_identification_cn.png",
            "ideal_residual": SECTION4_FIGURES / "fig4_6_ideal_residual_cn.png",
        }
        figures = []
        title_map = {
            "sisso_correlation_matrix": "SISSO 入选特征相关性矩阵",
            "sisso_search_path": "SISSO 公式搜索路径",
            "prediction_scatter": "SISSO 预测-真实散点与残差",
            "dl_identification": "深度学习闭包识别",
            "ideal_residual": "理论嵌入残差模型",
        }
        for fig_id, src in figure_sources.items():
            if src.exists():
                suffix = src.suffix
                dest = fig_dir / f"{fig_id}{suffix}"
                shutil.copy2(src, dest)
                figures.append({"id": fig_id, "title": title_map[fig_id], "url": f"/artifacts/jobs/{job_id}/figures/{dest.name}"})

        group6 = next(
            item for item in metric_rows if item["model"] == "direct_physical_siiso_6" and item["split"] == "group_holdout"
        )
        static4 = next(
            item for item in metric_rows if item["model"] == "static_siiso_4" and item["split"] == "group_holdout"
        )
        dl = next(item for item in metric_rows if item["model"] == "MemoryPairNet")
        explanation = (
            f"预置毛细二体场景调用第四章正式训练产物。整轨迹六项 SISSO 公式 R²={group6['test_r2']:.6f}，"
            f"深度学习记忆模型 R²={dl['test_r2']:.6f}；静态四项对照 R²={static4['test_r2']:.6f}。"
            "这组结果共同说明接触前二体毛细过程需要理论主干、短时历史和条件调制共同描述。"
        )

        formulas = []
        for model, split, title in [
            ("direct_physical_siiso_6", "random", "随机六项结构解释公式"),
            ("direct_physical_siiso_6", "group_holdout", "整轨迹六项主验证公式"),
            ("direct_physical_siiso_10", "group_holdout", "整轨迹十项稳定性公式"),
        ]:
            match = metrics_df[(metrics_df["model"] == model) & (metrics_df["split"] == split)]
            if not match.empty:
                formula = str(match.iloc[0]["formula"])
                terms = selected_df[(selected_df["model"] == model) & (selected_df["split"] == split)]["name"].tolist()
                formulas.append({"name": title, "formula": formula, "selected": terms})

        (report_dir / "formula_report.md").write_text(
            "\n".join(["# 预置毛细二体训练结果", "", explanation, "", f"主验证公式：`{group6['formula']}`"]),
            encoding="utf-8",
        )
        figure_text_summaries = build_preset_figure_text_summaries(metric_rows, selected_df, feature_df)
        (report_dir / "figure_text_summaries.json").write_text(
            json.dumps(_jsonable(figure_text_summaries), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        artifacts = {
            "figures": figures,
            "tables": [
                {"id": "metrics_summary", "url": f"/artifacts/jobs/{job_id}/tables/metrics_summary.csv"},
                {"id": "sisso_selected_terms", "url": f"/artifacts/jobs/{job_id}/tables/sisso_selected_terms.csv"},
                {"id": "feature_library", "url": f"/artifacts/jobs/{job_id}/tables/feature_library.csv"},
            ],
            "reports": [
                {"id": "formula_report", "url": f"/artifacts/jobs/{job_id}/reports/formula_report.md"},
                {"id": "figure_text_summaries", "url": f"/artifacts/jobs/{job_id}/reports/figure_text_summaries.json"},
            ],
        }
        manifest = {
            "job_id": job_id,
            "scenario": "capillary_pair_approach",
            "target": "v_app=-dr/dt",
            "source": "preset_formal_results",
            "sample_count": int(len(pd.read_csv(CAPILLARY_TABLES / "highr2_stable_approach_windows.csv"))),
            "feature_count": int(len(feature_df)),
            "split_summary": {
                "main_split": "group_holdout",
                "shared_indices": True,
                "message": "预置场景使用第四章正式训练产物；上传 CSV 使用本地轻量重算链路。",
            },
            "metrics": _jsonable(metric_rows),
            "formulas": _jsonable(formulas),
            "selected_terms": _jsonable(selected_df.to_dict(orient="records")),
            "figure_text_summaries": _jsonable(figure_text_summaries),
            "artifacts": artifacts,
            "teaching_explanation": explanation,
        }
        (job_dir / "result_manifest.json").write_text(json.dumps(_jsonable(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
        job["status"] = "completed"
        job["progress"] = 1.0
        job["result"] = _jsonable(manifest)
        job["log_tail"] = [
            "已载入第四章正式毛细二体训练结果。",
            f"SISSO 六项整轨迹留出 R²={group6['test_r2']:.6f}。",
            f"MemoryPairNet 整轨迹留出 R²={dl['test_r2']:.6f}。",
        ]
    except Exception as exc:
        job["status"] = "failed"
        job["progress"] = 1.0
        job["error"] = str(exc)
        job["log_tail"] = [f"载入预置结果失败：{exc}"]


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "physical-law-training-console", "version": "0.1.0"}


@app.post("/api/datasets/inspect")
def inspect_dataset(request: InspectRequest) -> dict[str, Any]:
    dataset_id = _new_id("ds")
    flags: list[dict[str, str]] = []
    if request.preset_scenario == "capillary_pair_approach" or not request.csv_text:
        samples = _read_preset_pair_samples()
        profile = _make_dataset_profile(
            "preset",
            samples,
            list(samples.columns),
            {
                "input_mode": "preset_pair_distance_table",
                "physical_scenario": "capillary_pair_approach",
                "unit_hint": "mm",
                "particle_count_mode": 2,
            },
        )
        flags.append({"level": "info", "message": "已载入预置二体毛细接触前样本，可直接训练。"})
    else:
        try:
            samples, extra, flags = _parse_uploaded_csv(request.csv_text, request.fps, request.unit)
            raw_columns = list(pd.read_csv(io.StringIO(request.csv_text), nrows=2).columns)
            profile = _make_dataset_profile("upload", samples, raw_columns, extra)
            if not profile.get("can_group_holdout"):
                flags.append({"level": "warning", "message": "轨迹数量不足，整轨迹留出会降级为随机留出。"})
            else:
                flags.append({"level": "info", "message": "字段完整，可执行二体训练流程。"})
        except Exception as exc:
            return {
                "ok": False,
                "error": {"code": "DATASET_INSPECT_FAILED", "message": str(exc)},
                "quality_flags": [{"level": "error", "message": str(exc)}],
            }
    DATASETS[dataset_id] = {"samples": samples, "profile": profile}
    preview = samples.head(6).to_dict(orient="records")
    return {
        "ok": True,
        "dataset_id": dataset_id,
        "profile": profile,
        "quality_flags": flags,
        "preview": {"sample_rows": _jsonable(preview)},
    }


@app.post("/api/ai/propose-plan")
def propose_plan(request: AiPlanRequest) -> dict[str, Any]:
    if request.dataset_id not in DATASETS:
        return {"ok": False, "error": {"code": "DATASET_NOT_FOUND", "message": "未找到数据集，请先完成数据体检。"}}
    plan_id = _new_id("plan")
    plan = default_plan(request.dataset_id, request.user_physics_note)
    PLANS[plan_id] = plan
    return {
        "ok": True,
        "plan_id": plan_id,
        "validated_plan": plan,
        "validation_messages": [
            {"level": "info", "message": "已生成毛细二体 v1 默认训练方案。"},
            {"level": "info", "message": "本地训练只调用内置目标构造器、特征算符库和训练器。"},
        ],
        "requires_user_confirmation": True,
    }


@app.post("/api/ai/chat")
def ai_chat(request: AiChatRequest) -> dict[str, Any]:
    return _call_chat_completion(
        endpoint=request.endpoint,
        model=request.model,
        api_key=request.api_key,
        thinking_enabled=request.thinking_enabled,
        reasoning_effort=request.reasoning_effort,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是物理实验竞赛平台中的教学解释助手。"
                    "只能基于用户给出的上下文、图表摘要、公式和训练结果解释，"
                    "不要编造未提供的数据，不要声称恢复了唯一微观力律。"
                    "回答要简洁，通常 2 到 4 个短段落即可。"
                    "只解释当前上下文对应的模块，不要把其他案例或方程类型混入。"
                    "如果上下文中包含“最近一次训练结果摘要”，必须读取其中的指标、公式、入选特征和图表标题后再回答；"
                    "不得在已有公式时要求用户重新提供公式。"
                    "数学公式使用 LaTeX；行间公式使用 $$...$$。"
                    "不要输出 usage、token、接口调试信息。"
                ),
            },
            {
                "role": "user",
                "content": f"上下文：\n{request.context}\n\n问题：{request.question}",
            },
        ],
    )


@app.post("/api/ai/explain-training-result")
def explain_training_result(request: ExplainTrainingResultRequest) -> dict[str, Any]:
    job = JOBS.get(request.job_id)
    if not job or job.get("status") != "completed" or "result" not in job:
        return {"ok": False, "error": {"code": "RESULT_NOT_FOUND", "message": "未找到可解释的训练结果。"}}
    if not request.question.strip():
        return {"ok": False, "error": {"code": "EMPTY_QUESTION", "message": "请先输入要询问的问题。"}}

    result_context = _build_training_result_ai_context(job["result"])
    context_json = json.dumps(_jsonable(result_context), ensure_ascii=False, indent=2)
    messages = [
        {
            "role": "system",
            "content": (
                "你是物理实验竞赛训练平台中的结果讲解助手。"
                "你的任务是阅读本次训练结果摘要，然后回答用户提出的开放问题。"
                "只能依据给定的结果 JSON、指标、公式、入选特征和图表摘要解释；"
                "不要引用未提供的原始 CSV、未提供的实验细节或新的物理结论。"
                "你不能读取 PNG 图片像素；当用户要求解释图像时，必须依据 figure_text_summaries 中的坐标轴、关键数值和图意摘要。"
                "不要声称自己看到了图中的视觉细节。"
                "回答面向物理专业评委和学生，先讲判断，再讲证据，再讲边界。"
                "语气要像竞赛报告讲解，不要使用内部开发、接口调试、token、usage 等表述。"
                "公式使用 Markdown 数学语法：行内用 `$...$`，行间用 `$$...$$`。"
                "优先控制在 4 到 7 个短段落；如果用户要求细节，可以适当展开。"
            ),
        },
        {
            "role": "user",
            "content": (
                "本次训练结果摘要如下。注意：这里没有完整 CSV，也没有原始轨迹逐帧数据。\n"
                f"```json\n{context_json}\n```\n\n"
                f"用户问题：{request.question.strip()}"
            ),
        },
    ]
    response = _call_chat_completion(
        endpoint=request.endpoint,
        model=request.model,
        api_key=request.api_key,
        thinking_enabled=request.thinking_enabled,
        reasoning_effort=request.reasoning_effort,
        temperature=0.18,
        messages=messages,
    )
    if not response.get("ok"):
        return response
    return {
        "ok": True,
        "explanation": response.get("content", ""),
        "reasoning_content": response.get("reasoning_content", ""),
        "usage": response.get("usage", {}),
        "model": response.get("model", request.model),
        "used_context": {
            "metric_count": len(result_context["metrics"]),
            "formula_count": len(result_context["formulas"]),
            "selected_term_count": len(result_context["selected_terms"]),
            "omitted_selected_term_count": result_context["omitted_selected_term_count"],
            "figure_count": len(result_context["figures"]),
        },
    }


@app.post("/api/training/start")
def start_training(request: TrainingStartRequest) -> dict[str, Any]:
    if request.dataset_id not in DATASETS:
        return {"ok": False, "error": {"code": "DATASET_NOT_FOUND", "message": "未找到数据集，请先完成数据体检。"}}
    if not request.confirmed_by_user:
        return {"ok": False, "error": {"code": "PLAN_NOT_CONFIRMED", "message": "请先确认训练方案。"}}
    job_id = _new_id("job")
    JOBS[job_id] = {
        "job_id": job_id,
        "dataset_id": request.dataset_id,
        "plan_id": request.plan_id,
        "run_name": request.run_name or "capillary_pair_training",
        "status": "queued",
        "progress": 0.02,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "log_tail": ["训练任务已创建。"],
    }
    dataset_source = DATASETS[request.dataset_id]["profile"].get("source")
    target = build_preset_formal_job if dataset_source == "preset" else run_training_job
    thread = Thread(target=target, args=(job_id,), daemon=True)
    thread.start()
    return {
        "ok": True,
        "job_id": job_id,
        "status": "queued",
        "expected_outputs": [
            "metrics_summary.csv",
            "sisso_selected_terms.csv",
            "sisso_correlation_matrix.png",
            "sisso_search_path.png",
            "prediction_scatter.png",
            "dl_loss_curve.png",
        ],
    }


@app.get("/api/training/{job_id}/status")
def training_status(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        return {"ok": False, "error": {"code": "JOB_NOT_FOUND", "message": "未找到训练任务。"}}
    return {
        "ok": True,
        "job_id": job_id,
        "status": job.get("status", "unknown"),
        "progress": job.get("progress", 0.0),
        "current_step": job.get("status", "unknown"),
        "log_tail": job.get("log_tail", []),
        "error": job.get("error"),
    }


@app.get("/api/training/{job_id}/results")
def training_results(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        return {"ok": False, "error": {"code": "JOB_NOT_FOUND", "message": "未找到训练任务。"}}
    if job.get("status") != "completed":
        return {"ok": False, "error": {"code": "JOB_NOT_COMPLETED", "message": "训练尚未完成。"}, "status": job.get("status")}
    return {"ok": True, "result": job["result"]}


@app.post("/api/ai/explain-results")
def explain_results(request: ExplainResultsRequest) -> dict[str, Any]:
    job = JOBS.get(request.job_id)
    if not job or job.get("status") != "completed":
        return {"ok": False, "error": {"code": "RESULT_NOT_FOUND", "message": "未找到可解释的训练结果。"}}
    result = job["result"]
    focus = request.focus or "解释本次训练结果。"
    metrics = result["metrics"]
    main = next((item for item in metrics if item["model"] == "direct_physical_siiso_6" and item["split"] == "group_holdout"), metrics[0])
    static = next((item for item in metrics if item["model"] == "static_siiso_4"), None)
    dl = next((item for item in metrics if item["model"].startswith("MemoryPairNet")), None)
    explanation = [
        f"问题：{focus}",
        f"主验证采用整轨迹留出，六项 SISSO-style 公式测试 R²={main['test_r2']:.6f}，RMSE={main['test_rmse']:.6f}。",
        "这说明公式不是只在相邻帧随机划分中成立，而是可以迁移到未参与训练的完整轨迹窗口。",
    ]
    if static:
        explanation.append(
            f"静态四项控制测试 R²={static['test_r2']:.6f}，它只读当前距离和条件，因此用于说明单一静态距离律不足。"
        )
    if dl:
        explanation.append(
            f"深度学习记忆模型测试 R²={dl['test_r2']:.6f}，提供了非线性闭包方向的补充证据。"
        )
    explanation.append("因此，本次平台训练支持的结论是：二体接触前毛细过程更适合写成理论主干、短时历史和条件调制共同作用的有效闭包。")
    return {
        "ok": True,
        "explanation": "\n".join(explanation),
        "used_evidence": [
            f"SISSO group_holdout R2={main['test_r2']:.6f}",
            f"selected formula={main['formula']}",
        ],
        "warnings": ["该解释只基于本次训练结果摘要，不生成新的物理结论。"],
    }
