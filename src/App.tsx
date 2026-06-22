import { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import type { LucideIcon } from "lucide-react";
import {
  Atom,
  Activity,
  AlertTriangle,
  Bot,
  BrainCircuit,
  CheckCircle2,
  ChevronRight,
  Database,
  FileText,
  GalleryVerticalEnd,
  GraduationCap,
  KeyRound,
  Orbit,
  Play,
  SendHorizonal,
  Sigma,
  Sparkles,
  UploadCloud,
  Workflow,
  X,
} from "lucide-react";
import "./App.css";
import "katex/dist/katex.min.css";
import {
  aiPrompts,
  caseStudies,
  equationFamilies,
  formulaComparisons,
  highLevelStats,
  methodologySteps,
  moduleContexts,
  navModules,
  type CaseId,
  type EquationFamilyId,
  type FormulaCaseId,
  type MetricItem,
  type ModuleId,
} from "./data/platformData";

const SESSION_KEY = "physical-law-demo-ai-config";
const API_BASE = "http://127.0.0.1:8000";

type FigureState = {
  src: string;
  title: string;
  caption: string;
} | null;

type AiConfig = {
  endpoint: string;
  model: string;
  apiKey: string;
};

type QualityFlag = {
  level: "info" | "warning" | "error" | string;
  message: string;
};

type DatasetProfile = {
  source?: string;
  input_mode?: string;
  physical_scenario?: string;
  n_rows?: number;
  n_trajectories?: number;
  columns?: string[];
  core_missing_rate?: number;
  median_dt?: number | null;
  can_construct_pair_distance?: boolean;
  can_construct_approach_speed?: boolean;
  can_group_holdout?: boolean;
  target?: string;
  unit_hint?: string;
};

type DatasetState = {
  dataset_id: string;
  profile: DatasetProfile;
  quality_flags: QualityFlag[];
  preview?: { sample_rows?: Record<string, unknown>[] };
};

type TrainingMetric = {
  model: string;
  split: string;
  role: string;
  candidate_count?: number | null;
  selected_count?: number | null;
  train_r2?: number | null;
  test_r2?: number | null;
  test_mae?: number | null;
  test_rmse?: number | null;
  formula?: string;
};

type TrainingFigure = {
  id: string;
  title: string;
  url: string;
};

type FigureTextSummary = {
  figure_id: string;
  title: string;
  chart_type?: string;
  axes?: Record<string, unknown>;
  key_values?: Record<string, unknown>;
  ai_readable_summary?: string;
  interpretation?: string;
  limits?: string;
};

type TrainingFormula = {
  name: string;
  formula: string;
  selected?: string[];
};

type TrainingSelectedTerm = {
  model?: string;
  split?: string;
  rank?: number;
  name?: string;
  group?: string;
  formula?: string;
  interpretation?: string;
  coefficient?: number;
  intercept?: number;
};

type TrainingResult = {
  job_id: string;
  scenario: string;
  target: string;
  source?: string;
  sample_count?: number;
  feature_count?: number;
  split_summary?: Record<string, unknown>;
  metrics: TrainingMetric[];
  formulas: TrainingFormula[];
  selected_terms?: TrainingSelectedTerm[];
  figure_text_summaries?: FigureTextSummary[];
  artifacts: {
    figures: TrainingFigure[];
    tables?: Array<{ id: string; url: string }>;
    reports?: Array<{ id: string; url: string }>;
  };
  teaching_explanation?: string;
};

type AiUsage = Record<string, unknown> | null;

const moduleIcons: Record<ModuleId, LucideIcon> = {
  overview: Orbit,
  design: Workflow,
  validation: GalleryVerticalEnd,
  formulas: Sigma,
  train: Activity,
  ai: Bot,
};

const caseTraceMap: Record<CaseId, { title: string; values: number[]; left: string; right: string }> = {
  dusty: {
    title: "从静态项到四机制闭包的精度提升示意",
    values: [0.18, 0.28, 0.43, 0.58, 0.71, 0.84, 0.92, 0.97],
    left: "pair-only",
    right: "四机制压缩",
  },
  capillary: {
    title: "接近速度主干与历史修正示意",
    values: [0.92, 0.83, 0.73, 0.63, 0.56, 0.47, 0.41, 0.35],
    left: "大距离",
    right: "接触前",
  },
  "stochastic-demo": {
    title: "漂移-扩散轨迹示意",
    values: [0.36, 0.51, 0.42, 0.61, 0.49, 0.67, 0.59, 0.74, 0.63],
    left: "初始时刻",
    right: "统计终点",
  },
  bowl: {
    title: "中心势回归示意",
    values: [0.88, 0.71, 0.54, 0.41, 0.29, 0.24, 0.17, 0.12],
    left: "偏离中心",
    right: "回到中心",
  },
};

function loadAiConfig(): AiConfig {
  if (typeof window === "undefined") {
    return { endpoint: "https://api.deepseek.com", model: "deepseek-v4-pro", apiKey: "" };
  }
  try {
    const raw = window.sessionStorage.getItem(SESSION_KEY);
    if (!raw) {
      return { endpoint: "https://api.deepseek.com", model: "deepseek-v4-pro", apiKey: "" };
    }
    const parsed = JSON.parse(raw) as Partial<AiConfig>;
    return {
      endpoint: parsed.endpoint ?? "https://api.deepseek.com",
      model: parsed.model ?? "deepseek-v4-pro",
      apiKey: parsed.apiKey ?? "",
    };
  } catch {
    return { endpoint: "https://api.deepseek.com", model: "deepseek-v4-pro", apiKey: "" };
  }
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

function toneClass(tone?: MetricItem["tone"]): string {
  switch (tone) {
    case "primary":
      return "metric-card tone-primary";
    case "success":
      return "metric-card tone-success";
    case "warning":
      return "metric-card tone-warning";
    case "danger":
      return "metric-card tone-danger";
    default:
      return "metric-card tone-neutral";
  }
}

function MiniTrace({
  values,
  title,
  leftLabel,
  rightLabel,
}: {
  values: number[];
  title: string;
  leftLabel: string;
  rightLabel: string;
}) {
  const width = 420;
  const height = 140;
  const padding = 14;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const scaleX = (index: number) => padding + (index / (values.length - 1)) * (width - padding * 2);
  const scaleY = (value: number) =>
    height - padding - ((value - min) / Math.max(max - min, 0.001)) * (height - padding * 2);

  const line = values.map((value, index) => `${scaleX(index)},${scaleY(value)}`).join(" ");
  const area = `${padding},${height - padding} ${line} ${width - padding},${height - padding}`;

  return (
    <div className="trace-panel">
      <div className="trace-header">
        <span>{title}</span>
        <span className="trace-axis-label">{leftLabel}</span>
        <span className="trace-axis-label">{rightLabel}</span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="trace-svg" role="img" aria-label={title}>
        <defs>
          <linearGradient id="traceGradient" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="rgba(58, 110, 255, 0.34)" />
            <stop offset="100%" stopColor="rgba(58, 110, 255, 0.04)" />
          </linearGradient>
        </defs>
        <polyline points={area} fill="url(#traceGradient)" stroke="none" />
        <polyline points={line} fill="none" stroke="#335dff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
        {values.map((value, index) => (
          <circle key={`${value}-${index}`} cx={scaleX(index)} cy={scaleY(value)} r="3.6" fill="#0f172a" />
        ))}
      </svg>
    </div>
  );
}

function FigureCard({
  src,
  title,
  caption,
  onExpand,
}: {
  src: string;
  title: string;
  caption: string;
  onExpand: (figure: FigureState) => void;
}) {
  return (
    <figure className="figure-panel">
      <button
        type="button"
        className="figure-button"
        onClick={() => onExpand({ src, title, caption })}
        aria-label={`放大查看 ${title}`}
      >
        <img src={src} alt={title} className="figure-image" />
      </button>
      <figcaption className="figure-caption">
        <strong>{title}</strong>
        <span>{caption}</span>
      </figcaption>
    </figure>
  );
}

function normalizeMathMarkdown(content: string): string {
  return content
    .replace(/\\\[((?:.|\n)*?)\\\]/g, (_match, formula: string) => `\n\n$$\n${formula.trim()}\n$$\n\n`)
    .replace(/\\\(((?:.|\n)*?)\\\)/g, (_match, formula: string) => `$${formula.trim()}$`)
    .replace(/```(?:math|latex)\s*([\s\S]*?)```/g, (_match, formula: string) => `\n\n$$\n${formula.trim()}\n$$\n\n`);
}

function MarkdownMath({ content }: { content: string }) {
  const normalized = normalizeMathMarkdown(content);
  return (
    <div className="markdown-body">
      <ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[rehypeKatex]}>
        {normalized}
      </ReactMarkdown>
    </div>
  );
}

function fmtMetric(value?: number | null): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(6) : "-";
}

function buildTrainingContextSummary(result: TrainingResult | null): string {
  if (!result) {
    return "";
  }
  const lines: string[] = [
    "最近一次训练结果摘要：",
    `- 场景：${result.scenario}`,
    `- 目标量：${result.target}`,
    `- 样本数：${result.sample_count ?? "-"}`,
    `- 候选特征算符数：${result.feature_count ?? "-"}`,
  ];
  const splitSummary = result.split_summary ? JSON.stringify(result.split_summary) : "";
  if (splitSummary) {
    lines.push(`- 划分摘要：${splitSummary}`);
  }
  if (result.metrics?.length) {
    lines.push("指标表：");
    result.metrics.forEach((metric) => {
      lines.push(
        `- ${metric.model} / ${metric.split} / ${metric.role}: test R^2=${fmtMetric(metric.test_r2)}, RMSE=${fmtMetric(
          metric.test_rmse
        )}, 候选=${metric.candidate_count ?? "-"}, 入选=${metric.selected_count ?? "-"}`
      );
      if (metric.formula) {
        lines.push(`  公式：${metric.formula}`);
      }
    });
  }
  if (result.formulas?.length) {
    lines.push("显式公式：");
    result.formulas.forEach((formula) => {
      lines.push(`- ${formula.name}: ${formula.formula}`);
      if (formula.selected?.length) {
        lines.push(`  入选项：${formula.selected.join(", ")}`);
      }
    });
  }
  const selectedTerms = result.selected_terms?.slice(0, 36) ?? [];
  if (selectedTerms.length) {
    lines.push("入选特征解释：");
    selectedTerms.forEach((term) => {
      const coeff = typeof term.coefficient === "number" ? `，系数=${term.coefficient.toPrecision(5)}` : "";
      lines.push(
        `- ${term.model ?? "-"} / ${term.split ?? "-"} #${term.rank ?? "-"} ${term.name ?? "-"}${coeff}: ${
          term.formula ?? "-"
        }；物理含义：${term.interpretation ?? term.group ?? "-"}`
      );
    });
  }
  if (result.artifacts?.figures?.length) {
    lines.push("训练图表：");
    result.artifacts.figures.forEach((figure) => {
      lines.push(`- ${figure.id}: ${figure.title}`);
    });
  }
  if (result.figure_text_summaries?.length) {
    lines.push("图像文本摘要（AI 不能识图时用于替代读图）：");
    result.figure_text_summaries.forEach((figure) => {
      lines.push(`- 图 ${figure.figure_id}：${figure.title}`);
      if (figure.chart_type) {
        lines.push(`  图类型：${figure.chart_type}`);
      }
      if (figure.axes) {
        lines.push(`  坐标轴/维度：${JSON.stringify(figure.axes)}`);
      }
      if (figure.key_values) {
        lines.push(`  关键数值：${JSON.stringify(figure.key_values)}`);
      }
      if (figure.ai_readable_summary) {
        lines.push(`  图意摘要：${figure.ai_readable_summary}`);
      }
      if (figure.interpretation) {
        lines.push(`  可支持的解释：${figure.interpretation}`);
      }
      if (figure.limits) {
        lines.push(`  读图边界：${figure.limits}`);
      }
    });
  }
  lines.push("解释边界：只能基于上述训练结果摘要作教学解读；不要要求用户重新提供刚才已经列出的公式；不要外推到未训练体系。");
  lines.push("读图要求：AI 不能直接读取 PNG；如需解释图片，必须依据“图像文本摘要”中的坐标轴、关键数值和图意摘要。");
  return lines.join("\n");
}

function figureCaptionForAi(result: TrainingResult, figure: TrainingFigure): string {
  const summary = result.figure_text_summaries?.find((item) => item.figure_id === figure.id);
  if (!summary) {
    return "训练过程中自然生成的诊断图。当前图像只作为视觉展示，AI 将依据指标、公式和表格摘要解释。";
  }
  return `AI 可读摘要：${summary.ai_readable_summary ?? summary.interpretation ?? "该图已转义为结构化文本摘要。"}`;
}

function App() {
  const [activeModule, setActiveModule] = useState<ModuleId>("overview");
  const [activeEquation, setActiveEquation] = useState<EquationFamilyId>("inertial");
  const [activeCase, setActiveCase] = useState<CaseId>("dusty");
  const [activeFormula, setActiveFormula] = useState<FormulaCaseId>("dusty");
  const [figureState, setFigureState] = useState<FigureState>(null);
  const [aiConfig, setAiConfig] = useState<AiConfig>(() => loadAiConfig());
  const [aiQuestion, setAiQuestion] = useState<string>(aiPrompts[0]);
  const [aiResponse, setAiResponse] = useState<string>("");
  const [aiUsage, setAiUsage] = useState<AiUsage>(null);
  const [aiError, setAiError] = useState<string>("");
  const [aiLoading, setAiLoading] = useState<boolean>(false);
  const [datasetState, setDatasetState] = useState<DatasetState | null>(null);
  const [planState, setPlanState] = useState<Record<string, unknown> | null>(null);
  const [planId, setPlanId] = useState<string>("");
  const [physicsNote, setPhysicsNote] = useState<string>(
    "这是水面上两个毛细浮子的接触前靠近轨迹，坐标单位为 mm，帧率为 60 fps。接触后的粘连阶段不进入训练。"
  );
  const [csvFileName, setCsvFileName] = useState<string>("");
  const [trainJobId, setTrainJobId] = useState<string>("");
  const [trainStatus, setTrainStatus] = useState<string>("");
  const [trainProgress, setTrainProgress] = useState<number>(0);
  const [trainLogs, setTrainLogs] = useState<string[]>([]);
  const [trainingResult, setTrainingResult] = useState<TrainingResult | null>(null);
  const [trainingQuestion, setTrainingQuestion] = useState<string>(
    "请解释本次二体毛细训练中 SISSO、深度学习和静态控制的关系。"
  );
  const [trainingExplanation, setTrainingExplanation] = useState<string>("");
  const [trainingExplanationUsage, setTrainingExplanationUsage] = useState<AiUsage>(null);
  const [trainingError, setTrainingError] = useState<string>("");
  const [trainingBusy, setTrainingBusy] = useState<boolean>(false);

  useEffect(() => {
    if (typeof window !== "undefined") {
      window.sessionStorage.setItem(SESSION_KEY, JSON.stringify(aiConfig));
    }
  }, [aiConfig]);

  const currentModule = navModules.find((item) => item.id === activeModule) ?? navModules[0];
  const currentEquation = equationFamilies.find((item) => item.id === activeEquation) ?? equationFamilies[0];
  const currentCase = caseStudies.find((item) => item.id === activeCase) ?? caseStudies[0];
  const currentFormula = formulaComparisons.find((item) => item.id === activeFormula) ?? formulaComparisons[0];
  const currentTrace = caseTraceMap[activeCase];
  const trainingContextSummary = useMemo(() => buildTrainingContextSummary(trainingResult), [trainingResult]);

  const aiContext = useMemo(() => {
    const base = [`当前模块：${currentModule.title}`, moduleContexts[activeModule]];
    if (activeModule === "design") {
      base.push(`当前方程类型：${currentEquation.title}`);
      base.push(`当前方程：${currentEquation.equation}`);
      base.push(`稳定目标：${currentEquation.target}`);
    }
    if (activeModule === "validation") {
      base.push(`当前案例：${currentCase.title}`);
      base.push(`案例职责：${currentCase.role}`);
      base.push(`核心公式：${currentCase.mainFormula}`);
    }
    if (activeModule === "formulas") {
      base.push(`当前公式对照：${currentFormula.title}`);
      base.push(`定位：${currentFormula.positioning}`);
    }
    if (activeModule === "train") {
      base.push("训练控制台边界：第一版只面向二体毛细接触前体系。AI 只做方案建议和教学解释，不生成可执行代码。");
    }
    if (trainingContextSummary) {
      base.push(trainingContextSummary);
      base.push("如果用户询问“本次训练”“刚才的公式”“SISSO 结果”“深度学习拟合效果”，必须优先使用上面的最近一次训练结果摘要回答。");
    }
    base.push("回答要求：用 2 到 4 个短段落回答；只解释当前模块和已提供的最近训练结果，不要把其他案例混进来；公式必须使用 LaTeX，行间公式用 $$...$$；不要附加 usage 或接口调试信息。");
    return base.join("\n");
  }, [activeModule, currentModule, currentEquation, currentCase, currentFormula, trainingContextSummary]);

  async function handleAiSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setAiError("");
    setAiResponse("");
    setAiUsage(null);
    const endpoint = aiConfig.endpoint.trim();
    const model = aiConfig.model.trim();
    const apiKey = aiConfig.apiKey.trim();

    if (!endpoint) {
      setAiError("请先填写兼容 OpenAI 的聊天接口地址。");
      return;
    }
    if (!model) {
      setAiError("请先填写模型名称。");
      return;
    }
    if (!apiKey) {
      setAiError("请先填写你自己的 API key。");
      return;
    }
    if (!aiQuestion.trim()) {
      setAiError("请先输入一个需要解释的问题。");
      return;
    }

    setAiLoading(true);
    try {
      const payload = await apiPost<{
        content?: string;
        reasoning_content?: string;
        usage?: Record<string, unknown>;
      }>("/api/ai/chat", {
        endpoint,
        model,
        api_key: apiKey,
        question: aiQuestion.trim(),
        context: aiContext,
        thinking_enabled: model === "deepseek-v4-pro",
        reasoning_effort: "high",
      });

      const content = payload.content?.trim();
      if (!content) {
        throw new Error("接口返回为空，请检查 endpoint、model 或 key。");
      }
      setAiResponse(content);
      setAiUsage(payload.usage ?? null);
    } catch (error) {
      setAiError(error instanceof Error ? error.message : "请求失败，请检查网络或接口配置。");
    } finally {
      setAiLoading(false);
    }
  }

  async function apiPost<T>(path: string, body: unknown): Promise<T> {
    const response = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = (await response.json()) as T & { ok?: boolean; error?: { message?: string } };
    if (!response.ok || payload.ok === false) {
      throw new Error(payload.error?.message ?? "本地后端请求失败。");
    }
    return payload;
  }

  async function apiGet<T>(path: string): Promise<T> {
    const response = await fetch(`${API_BASE}${path}`);
    const payload = (await response.json()) as T & { ok?: boolean; error?: { message?: string } };
    if (!response.ok || payload.ok === false) {
      throw new Error(payload.error?.message ?? "本地后端请求失败。");
    }
    return payload;
  }

  function resetTrainingResult() {
    setPlanState(null);
    setPlanId("");
    setTrainJobId("");
    setTrainStatus("");
    setTrainProgress(0);
    setTrainLogs([]);
    setTrainingResult(null);
    setTrainingExplanation("");
    setTrainingExplanationUsage(null);
    setTrainingError("");
  }

  async function inspectPresetDataset() {
    setTrainingBusy(true);
    setTrainingError("");
    resetTrainingResult();
    try {
      const payload = await apiPost<{ dataset_id: string; profile: DatasetProfile; quality_flags: QualityFlag[]; preview?: DatasetState["preview"] }>(
        "/api/datasets/inspect",
        { preset_scenario: "capillary_pair_approach" }
      );
      setDatasetState(payload);
      setCsvFileName("预置二体毛细接触前数据");
    } catch (error) {
      setTrainingError(error instanceof Error ? error.message : "数据体检失败。请确认后端已启动。");
    } finally {
      setTrainingBusy(false);
    }
  }

  async function inspectCsvFile(file: File) {
    setTrainingBusy(true);
    setTrainingError("");
    resetTrainingResult();
    try {
      const text = await file.text();
      const payload = await apiPost<{ dataset_id: string; profile: DatasetProfile; quality_flags: QualityFlag[]; preview?: DatasetState["preview"] }>(
        "/api/datasets/inspect",
        {
          csv_text: text,
          filename: file.name,
          scenario_hint: "capillary_pair_approach",
          fps: 60,
        }
      );
      setDatasetState(payload);
      setCsvFileName(file.name);
    } catch (error) {
      setTrainingError(error instanceof Error ? error.message : "CSV 体检失败。");
    } finally {
      setTrainingBusy(false);
    }
  }

  async function proposeTrainingPlan() {
    if (!datasetState) {
      setTrainingError("请先完成数据体检。");
      return;
    }
    setTrainingBusy(true);
    setTrainingError("");
    try {
      const payload = await apiPost<{
        plan_id: string;
        validated_plan: Record<string, unknown>;
        validation_messages?: QualityFlag[];
      }>("/api/ai/propose-plan", {
        dataset_id: datasetState.dataset_id,
        user_physics_note: physicsNote,
      });
      setPlanId(payload.plan_id);
      setPlanState(payload.validated_plan);
      setTrainLogs(payload.validation_messages?.map((item) => item.message) ?? []);
    } catch (error) {
      setTrainingError(error instanceof Error ? error.message : "方案生成失败。");
    } finally {
      setTrainingBusy(false);
    }
  }

  async function startTraining() {
    if (!datasetState) {
      setTrainingError("请先完成数据体检。");
      return;
    }
    if (!planId) {
      setTrainingError("请先生成并确认训练方案。");
      return;
    }
    setTrainingBusy(true);
    setTrainingError("");
    setTrainingResult(null);
    setTrainingExplanation("");
    setTrainingExplanationUsage(null);
    try {
      const payload = await apiPost<{ job_id: string; status: string }>("/api/training/start", {
        dataset_id: datasetState.dataset_id,
        plan_id: planId,
        run_name: "capillary_pair_console",
        confirmed_by_user: true,
      });
      setTrainJobId(payload.job_id);
      setTrainStatus(payload.status);
      setTrainProgress(0.02);
    } catch (error) {
      setTrainingError(error instanceof Error ? error.message : "启动训练失败。");
      setTrainingBusy(false);
    }
  }

  useEffect(() => {
    if (!trainJobId || trainStatus === "completed" || trainStatus === "failed") {
      return undefined;
    }
    const timer = window.setInterval(async () => {
      try {
        const status = await apiGet<{
          status: string;
          progress: number;
          log_tail?: string[];
          error?: string;
        }>(`/api/training/${trainJobId}/status`);
        setTrainStatus(status.status);
        setTrainProgress(status.progress ?? 0);
        setTrainLogs(status.log_tail ?? []);
        if (status.status === "failed") {
          setTrainingError(status.error ?? "训练失败。");
          setTrainingBusy(false);
        }
        if (status.status === "completed") {
          const resultPayload = await apiGet<{ result: TrainingResult }>(`/api/training/${trainJobId}/results`);
          setTrainingResult(resultPayload.result);
          setTrainingBusy(false);
        }
      } catch (error) {
        setTrainingError(error instanceof Error ? error.message : "轮询训练状态失败。");
        setTrainingBusy(false);
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [trainJobId, trainStatus]);

  async function explainTrainingResult() {
    if (!trainJobId || !trainingResult) {
      setTrainingError("请先完成训练。");
      return;
    }
    const endpoint = aiConfig.endpoint.trim();
    const model = aiConfig.model.trim();
    const apiKey = aiConfig.apiKey.trim();
    const question = trainingQuestion.trim();
    if (!endpoint) {
      setTrainingError("请先填写 DeepSeek/兼容 OpenAI 的接口地址。");
      return;
    }
    if (!model) {
      setTrainingError("请先填写模型名称。");
      return;
    }
    if (!apiKey) {
      setTrainingError("请先填写 API key。结果解释会通过本地后端转发给 DeepSeek。");
      return;
    }
    if (!question) {
      setTrainingError("请先输入一个要解释的问题。");
      return;
    }
    setTrainingBusy(true);
    setTrainingError("");
    setTrainingExplanation("");
    setTrainingExplanationUsage(null);
    try {
      const payload = await apiPost<{ explanation: string; usage?: Record<string, unknown> }>("/api/ai/explain-training-result", {
        job_id: trainJobId,
        question,
        endpoint,
        model,
        api_key: apiKey,
        thinking_enabled: model === "deepseek-v4-pro",
        reasoning_effort: "high",
      });
      setTrainingExplanation(payload.explanation);
      setTrainingExplanationUsage(payload.usage ?? null);
    } catch (error) {
      setTrainingError(error instanceof Error ? error.message : "结果解释失败。");
    } finally {
      setTrainingBusy(false);
    }
  }

  function renderOverview() {
    return (
      <div className="module-stack">
        <section className="panel section-grid section-grid-wide">
          <div className="panel-copy">
            <div className="section-head">
              <h2>研究顺序总览</h2>
              <p>
                这个本地演示版把前四部分已经形成的研究顺序压缩成一个可浏览页面。建议先看总览，再看设计过程，然后切换到案例验证和公式对照。
              </p>
            </div>
            <div className="stat-grid">
              {highLevelStats.map((item) => (
                <article key={item.label} className={toneClass(item.tone)}>
                  <span className="metric-label">{item.label}</span>
                  <strong className="metric-value">{item.value}</strong>
                  <span className="metric-helper">{item.helper}</span>
                </article>
              ))}
            </div>
            <div className="shortcut-row">
              <button type="button" className="shortcut-button" onClick={() => setActiveModule("design")}>
                <Workflow size={16} />
                看设计过程
              </button>
              <button
                type="button"
                className="shortcut-button"
                onClick={() => {
                  setActiveModule("validation");
                  setActiveCase("capillary");
                }}
              >
                <GalleryVerticalEnd size={16} />
                进入真实案例
              </button>
              <button
                type="button"
                className="shortcut-button"
                onClick={() => {
                  setActiveModule("formulas");
                  setActiveFormula("dusty");
                }}
              >
                <Sigma size={16} />
                对照显式公式
              </button>
            </div>
          </div>
          <FigureCard
            src="/figures/fig5_1.png"
            title="通用物理力律发现总览图"
            caption="把“方程建模 → 机制分解 → 物理约束学习 → 现象学闭包 → SISSO 压缩 → 多层验证”压缩成一条统一顺序。"
            onExpand={setFigureState}
          />
        </section>

        <section className="section-columns">
          <div className="panel">
            <div className="section-head compact">
              <h3>十步教学路径</h3>
              <p>真正要教会读者的，不是某个模型名字，而是一条能稳定复用的求解顺序。</p>
            </div>
            <ol className="ordered-flow">
              {methodologySteps.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ol>
          </div>

          <FigureCard
            src="/figures/fig5_6.png"
            title="教学平台信息架构图"
            caption="平台把方法展示、本地训练控制台和 AI 教学解释串成一个可操作入口；AI 只解释已有结果，不生成新的科研结论。"
            onExpand={setFigureState}
          />
        </section>

        <section className="section-columns">
          <div className="panel">
            <div className="section-head compact">
              <h3>辅助解释层</h3>
              <p>
                辅助解释层的任务，是帮助读者快速看到哪一类特征组更重要，而不是把辅助解释包装成新的机制定理。
              </p>
            </div>
            <ul className="bullet-block">
              <li>它服务于“看清特征组分工”，而不是替代前面的方程分析与闭包验证。</li>
              <li>当迁移到新体系时，它可以帮助我们判断结果更依赖瞬时骨架、环境结构还是历史项。</li>
              <li>因此它适合作为平台中的辅助解读层，而不是正文中的主证据层。</li>
            </ul>
          </div>

          <FigureCard
            src="/figures/fig5_5.png"
            title="group-SHAP 辅助解释图"
            caption="展示特征组重要性排序在教学页面中的位置：帮助理解，不替代物理推导。"
            onExpand={setFigureState}
          />
        </section>
      </div>
    );
  }

  function renderDesign() {
    return (
      <div className="module-stack">
        <section className="panel">
          <div className="section-head">
            <h2>先方程，后机制，再确定模型</h2>
            <p>
              这个项目最关键的设计原则，是先判断动力学方程类型和稳定目标，再决定输入空间与分支职责，而不是一开始就去挑某个网络结构。
            </p>
          </div>
          <div className="tab-row">
            {equationFamilies.map((family) => (
              <button
                key={family.id}
                type="button"
                className={family.id === activeEquation ? "tab-button is-active" : "tab-button"}
                onClick={() => setActiveEquation(family.id)}
              >
                {family.title}
              </button>
            ))}
          </div>

          <div className="section-grid section-grid-wide">
            <article className="equation-card">
              <div className="equation-tag">{currentEquation.example}</div>
              <h3>{currentEquation.title}</h3>
              <pre className="formula-display">{currentEquation.equation}</pre>
              <p className="equation-why">{currentEquation.why}</p>
              <div className="equation-meta">
                <div>
                  <span className="mini-label">稳定目标</span>
                  <p>{currentEquation.target}</p>
                </div>
                <div>
                  <span className="mini-label">典型输出</span>
                  <ul>
                    {currentEquation.outputs.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </div>
              </div>
              <div className="chip-list">
                {currentEquation.split.map((item) => (
                  <span key={item} className="chip">
                    {item}
                  </span>
                ))}
              </div>
            </article>

            <FigureCard
              src="/figures/fig5_2.png"
              title="从通用方程到分支设计的流程图"
              caption="展示从方程类型、机制分解、输入空间到分支职责的顺序，而不是从网络名字倒推。"
              onExpand={setFigureState}
            />
          </div>
        </section>

        <section className="section-columns">
          <FigureCard
            src="/figures/fig5_3.png"
            title="算法逻辑图"
            caption="把整套分析顺序固定为可以教学演示的十步流程。"
            onExpand={setFigureState}
          />

          <div className="panel">
            <div className="section-head compact">
              <h3>为什么这一步不能跳</h3>
              <p>如果跳过方程判断和目标构造，很多“模型优劣差异”其实只是目标选错了。</p>
            </div>
            <ul className="bullet-block">
              <li>惯性型问题若直接对噪声轨迹做二阶差分，监督目标会先被数值误差污染。</li>
              <li>过阻尼问题更自然的起点是理论主干，而不是强行恢复二阶加速度。</li>
              <li>随机型问题若不区分漂移项与扩散项，就会把噪声误写成确定性规律。</li>
              <li>因此“先有方程与机制，后有模型结构”不是风格选择，而是稳定建模的必要条件。</li>
            </ul>
          </div>
        </section>
      </div>
    );
  }

  function renderValidation() {
    return (
      <div className="module-stack">
        <section className="section-grid section-grid-wide">
          <div className="panel sidebar-list">
            <div className="section-head compact">
              <h2>案例切换</h2>
              <p>前两类是真实体系主验证，后两类是教学迁移案例。它们职责不同，但都服务于同一条分析顺序。</p>
            </div>
            <div className="case-list">
              {caseStudies.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={item.id === activeCase ? "case-button is-active" : "case-button"}
                  onClick={() => setActiveCase(item.id)}
                >
                  <div>
                    <strong>{item.title}</strong>
                    <span>{item.level}</span>
                  </div>
                  <ChevronRight size={16} />
                </button>
              ))}
            </div>
          </div>

          <div className="panel">
            <div className="case-headline">
              <div>
                <div className="badge-row">
                  <span className="badge strong">{currentCase.level}</span>
                  <span className="badge">{currentCase.equationType}</span>
                </div>
                <h2>{currentCase.title}</h2>
                <p>{currentCase.headline}</p>
              </div>
            </div>

            <div className="case-summary-band">
              <div>
                <span className="mini-label">在分析顺序中的角色</span>
                <p>{currentCase.role}</p>
              </div>
              <div>
                <span className="mini-label">核心公式</span>
                <pre className="formula-inline">{currentCase.mainFormula}</pre>
              </div>
            </div>

            <p className="case-summary">{currentCase.summary}</p>

            <div className="stat-grid">
              {currentCase.metrics.map((item) => {
                const width =
                  typeof item.numeric === "number" && item.numeric >= 0 ? `${clamp(item.numeric, 0, 1) * 100}%` : "0%";
                return (
                  <article key={item.label} className={toneClass(item.tone)}>
                    <span className="metric-label">{item.label}</span>
                    <strong className="metric-value">{item.value}</strong>
                    <span className="metric-helper">{item.helper}</span>
                    {typeof item.numeric === "number" && item.numeric >= 0 ? (
                      <div className="meter-track">
                        <div className="meter-fill" style={{ width }} />
                      </div>
                    ) : (
                      <div className="meter-negative">对照失效 / 仅作反例</div>
                    )}
                  </article>
                );
              })}
            </div>

            <div className="section-columns dense">
              <div className="panel inset-panel">
                <div className="section-head compact">
                  <h3>关键证据</h3>
                  <p>这里不重复整章正文，而是抓住最应该被演示平台保留下来的证据链。</p>
                </div>
                <ul className="bullet-block">
                  {currentCase.evidence.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>

              <div className="panel inset-panel">
                <div className="section-head compact">
                  <h3>讲解顺序</h3>
                  <p>面向学生时，这个案例最适合按下面三步去讲。</p>
                </div>
                <ol className="ordered-flow compact">
                  {currentCase.lessonPath.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ol>
              </div>
            </div>

            <MiniTrace
              title={currentTrace.title}
              values={currentTrace.values}
              leftLabel={currentTrace.left}
              rightLabel={currentTrace.right}
            />
          </div>
        </section>

        <section className="section-columns">
          {currentCase.figures.map((figure) => (
            <FigureCard
              key={figure.src}
              src={figure.src}
              title={figure.title}
              caption={figure.caption}
              onExpand={setFigureState}
            />
          ))}
        </section>

        <section className="section-columns">
          <FigureCard
            src="/figures/fig5_4.png"
            title="四体系验证矩阵"
            caption="帮助读者区分主验证和教学验证，避免把所有案例写成同强度证据。"
            onExpand={setFigureState}
          />
          <FigureCard
            src="/figures/fig3_3.png"
            title="显式公式性能比较"
            caption="展示精度、压缩和解释性的关系，帮助理解为什么解析压缩不能走极端。"
            onExpand={setFigureState}
          />
        </section>
      </div>
    );
  }

  function renderFormulas() {
    return (
      <div className="module-stack">
        <section className="panel">
          <div className="section-head">
            <h2>理论主干、现象学闭包与显式公式的分工</h2>
            <p>
              这一页不追求把所有公式都堆满，而是帮助读者看清楚三层结构：理论给主干，闭包负责补足真实动力学，SISSO 负责把高精度闭包整理成可比较的显式表达。
            </p>
          </div>

          <div className="tab-row">
            {formulaComparisons.map((item) => (
              <button
                key={item.id}
                type="button"
                className={item.id === activeFormula ? "tab-button is-active" : "tab-button"}
                onClick={() => setActiveFormula(item.id)}
              >
                {item.title}
              </button>
            ))}
          </div>

          <div className="formula-positioning">{currentFormula.positioning}</div>

          <div className="formula-stage-grid">
            {currentFormula.stages.map((stage) => (
              <article key={stage.title} className="formula-stage">
                <span className="stage-label">{stage.title}</span>
                <pre className="formula-display compact">{stage.formula}</pre>
                <p>{stage.explanation}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="section-columns">
          <div className="panel">
            <div className="section-head compact">
              <h3>逐项对应关系</h3>
              <p>公式对照最重要的不是形式像不像，而是结构职责能否一一对应。</p>
            </div>
            <div className="mapping-table">
              <div className="mapping-row header">
                <span>结构标签</span>
                <span>现象学闭包</span>
                <span>显式公式</span>
              </div>
              {currentFormula.mapping.map((row) => (
                <div className="mapping-row" key={row.label}>
                  <span>{row.label}</span>
                  <span>{row.closure}</span>
                  <span>{row.explicit}</span>
                </div>
              ))}
            </div>
          </div>

          {currentFormula.figure ? (
            <FigureCard
              src={currentFormula.figure}
              title="四机制与现象学闭包的对应关系"
              caption="展示解析压缩并不是推翻现象学模型，而是在另一条路径上整理出同样的机制分工。"
              onExpand={setFigureState}
            />
          ) : (
            <FigureCard
              src="/figures/capillary_residual.png"
              title="理想主干与神经残差分解"
              caption="最适合说明毛细浮子中“理论主干 + 历史修正”两层结构如何同时成立。"
              onExpand={setFigureState}
            />
          )}
        </section>
      </div>
    );
  }

  function renderTrainingConsole() {
    const mainMetric = trainingResult?.metrics.find(
      (item) => item.model === "direct_physical_siiso_6" && item.split === "group_holdout"
    );
    const statusLabels: Record<string, string> = {
      queued: "排队中",
      building_features: "生成特征算符",
      splitting: "生成共同划分",
      training_dl: "训练深度学习模型",
      training_sisso: "搜索显式公式",
      plotting: "生成图表",
      summarizing: "汇总结果",
      completed: "已完成",
      failed: "失败",
    };

    return (
      <div className="module-stack training-console">
        <section className="panel section-grid section-grid-wide">
          <div className="panel-copy">
            <div className="section-head">
              <h2>二体毛细本地训练控制台</h2>
              <p>
                第一版训练入口聚焦二体毛细接触前体系。平台先检查数据是否能构造 `r(t)` 和
                `v_app=-dr/dt`，再用同一划分运行深度学习闭包和 SISSO-style 显式公式搜索。
              </p>
            </div>

            <div className="training-action-grid">
              <button type="button" className="primary-button training-action" onClick={inspectPresetDataset} disabled={trainingBusy}>
                <Database size={17} />
                使用预置毛细数据
              </button>
              <label className="upload-action">
                <UploadCloud size={17} />
                <span>上传 CSV 体检</span>
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (file) {
                      void inspectCsvFile(file);
                    }
                  }}
                />
              </label>
              <button type="button" className="shortcut-button training-action" onClick={proposeTrainingPlan} disabled={!datasetState || trainingBusy}>
                <FileText size={17} />
                生成训练方案
              </button>
              <button type="button" className="primary-button training-action" onClick={startTraining} disabled={!planId || trainingBusy}>
                <Play size={17} />
                开始本地训练
              </button>
            </div>

            {trainingError ? (
              <div className="train-alert error">
                <AlertTriangle size={17} />
                <span>{trainingError}</span>
              </div>
            ) : null}

            <div className="train-progress-card">
              <div className="train-progress-head">
                <span>{trainStatus ? statusLabels[trainStatus] ?? trainStatus : "等待数据体检"}</span>
                <strong>{Math.round(trainProgress * 100)}%</strong>
              </div>
              <div className="train-progress-track">
                <div className="train-progress-fill" style={{ width: `${clamp(trainProgress, 0, 1) * 100}%` }} />
              </div>
              <div className="train-log-list">
                {(trainLogs.length ? trainLogs : ["预置场景可直接训练；上传 CSV 需满足二体长表规范。"]).map((item) => (
                  <span key={item}>{item}</span>
                ))}
              </div>
            </div>
          </div>

          <div className="panel inset-panel training-note-card">
            <div className="section-head compact">
              <h3>本地后端</h3>
              <p>启动本地训练服务后再使用训练控制台。默认地址为 http://127.0.0.1:8000。</p>
            </div>
            <pre className="formula-display compact">python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000</pre>
            <div className="chip-list">
              <span className="chip accent">FastAPI</span>
              <span className="chip accent">同一 train/test 划分</span>
              <span className="chip accent">AI 不生成代码</span>
            </div>
          </div>
        </section>

        <section className="section-columns">
          <div className="panel">
            <div className="section-head compact">
              <h3>数据体检</h3>
              <p>只有能稳定构造二体距离和接近速度的数据，才进入训练流程。</p>
            </div>
            {datasetState ? (
              <div className="profile-grid">
                <div>
                  <span className="mini-label">数据来源</span>
                  <strong>{csvFileName || datasetState.profile.source}</strong>
                </div>
                <div>
                  <span className="mini-label">样本行数</span>
                  <strong>{datasetState.profile.n_rows ?? "-"}</strong>
                </div>
                <div>
                  <span className="mini-label">轨迹数</span>
                  <strong>{datasetState.profile.n_trajectories ?? "-"}</strong>
                </div>
                <div>
                  <span className="mini-label">目标量</span>
                  <strong>{datasetState.profile.target ?? "v_app=-dr/dt"}</strong>
                </div>
                <div>
                  <span className="mini-label">可构造距离</span>
                  <strong>{datasetState.profile.can_construct_pair_distance ? "是" : "否"}</strong>
                </div>
                <div>
                  <span className="mini-label">可整轨迹留出</span>
                  <strong>{datasetState.profile.can_group_holdout ? "是" : "受限"}</strong>
                </div>
              </div>
            ) : (
              <div className="empty-state">请选择预置数据或上传 CSV。</div>
            )}
            {datasetState?.quality_flags?.length ? (
              <div className="flag-list">
                {datasetState.quality_flags.map((flag) => (
                  <div key={`${flag.level}-${flag.message}`} className={`flag-item ${flag.level}`}>
                    {flag.level === "error" ? <AlertTriangle size={15} /> : <CheckCircle2 size={15} />}
                    <span>{flag.message}</span>
                  </div>
                ))}
              </div>
            ) : null}
          </div>

          <div className="panel">
            <div className="section-head compact">
              <h3>方案确认</h3>
              <p>AI 只生成 JSON 方案，后端只执行白名单内的目标构造器、特征算符库和训练器。</p>
            </div>
            <label className="train-textarea">
              <span>实验说明</span>
              <textarea rows={5} value={physicsNote} onChange={(event) => setPhysicsNote(event.target.value)} />
            </label>
            {planState ? (
              <pre className="context-block plan-block">{JSON.stringify(planState, null, 2)}</pre>
            ) : (
              <div className="empty-state">完成数据体检后点击“生成训练方案”。</div>
            )}
          </div>
        </section>

        {trainingResult ? (
          <>
            <section className="panel">
              <div className="section-head">
                <h2>训练结果总览</h2>
                <p>
                  {trainingResult.teaching_explanation ??
                    "结果页汇总了同一划分下的深度学习闭包、SISSO-style 显式公式和控制模型。"}
                </p>
              </div>
              <div className="stat-grid">
                <article className="metric-card tone-primary">
                  <span className="metric-label">主验证 R²</span>
                  <strong className="metric-value">{mainMetric?.test_r2?.toFixed(6) ?? "-"}</strong>
                  <span className="metric-helper">整轨迹六项 SISSO-style 公式</span>
                </article>
                <article className="metric-card tone-success">
                  <span className="metric-label">候选算符</span>
                  <strong className="metric-value">{trainingResult.feature_count ?? "-"}</strong>
                  <span className="metric-helper">按物理家族生成，不让 AI 任意造算符</span>
                </article>
                <article className="metric-card tone-neutral">
                  <span className="metric-label">训练样本</span>
                  <strong className="metric-value">{trainingResult.sample_count ?? "-"}</strong>
                  <span className="metric-helper">{trainingResult.split_summary?.main_split ? `主划分：${trainingResult.split_summary.main_split}` : "同一 train/test 划分"}</span>
                </article>
              </div>

              <div className="metrics-table">
                <div className="metrics-row header">
                  <span>模型</span>
                  <span>划分</span>
                  <span>角色</span>
                  <span>R²</span>
                  <span>RMSE</span>
                </div>
                {trainingResult.metrics.map((metric) => (
                  <div className="metrics-row" key={`${metric.model}-${metric.split}-${metric.role}`}>
                    <span>{metric.model}</span>
                    <span>{metric.split}</span>
                    <span>{metric.role}</span>
                    <span>{typeof metric.test_r2 === "number" ? metric.test_r2.toFixed(6) : "-"}</span>
                    <span>{typeof metric.test_rmse === "number" ? metric.test_rmse.toFixed(6) : "-"}</span>
                  </div>
                ))}
              </div>
            </section>

            <section className="section-columns">
              {trainingResult.artifacts.figures.map((figure) => (
                <FigureCard
                  key={figure.id}
                  src={`${API_BASE}${figure.url}`}
                  title={figure.title}
                  caption={figureCaptionForAi(trainingResult, figure)}
                  onExpand={setFigureState}
                />
              ))}
            </section>

            <section className="section-columns">
              <div className="panel">
                <div className="section-head compact">
                  <h3>显式公式</h3>
                  <p>随机划分用于讲清公式如何产生；整轨迹留出用于泛化验证。</p>
                </div>
                <div className="formula-list">
                  {trainingResult.formulas.map((formula) => (
                    <article key={formula.name} className="formula-result-card">
                      <span className="stage-label">{formula.name}</span>
                      <pre className="formula-display compact">{formula.formula}</pre>
                      {formula.selected?.length ? (
                        <div className="chip-list">
                          {formula.selected.map((term) => (
                            <span key={`${formula.name}-${term}`} className="chip">
                              {term}
                            </span>
                          ))}
                        </div>
                      ) : null}
                    </article>
                  ))}
                </div>
              </div>

              <div className="panel">
                <div className="section-head compact">
                  <h3>结果解释</h3>
                  <p>向 DeepSeek 提问时，平台只发送本次训练的指标、公式、入选特征和图表摘要，不发送完整 CSV。</p>
                </div>
                <details className="result-ai-config">
                  <summary>AI 接口配置</summary>
                  <div className="result-ai-grid">
                    <label>
                      <span>接口地址</span>
                      <input
                        type="text"
                        value={aiConfig.endpoint}
                        onChange={(event) => setAiConfig((prev) => ({ ...prev, endpoint: event.target.value }))}
                        placeholder="https://api.deepseek.com"
                      />
                    </label>
                    <label>
                      <span>模型</span>
                      <input
                        type="text"
                        value={aiConfig.model}
                        onChange={(event) => setAiConfig((prev) => ({ ...prev, model: event.target.value }))}
                        placeholder="deepseek-v4-pro"
                      />
                    </label>
                    <label className="result-ai-key">
                      <span>API key</span>
                      <input
                        type="password"
                        value={aiConfig.apiKey}
                        onChange={(event) => setAiConfig((prev) => ({ ...prev, apiKey: event.target.value }))}
                        placeholder="只保存在当前浏览器会话"
                      />
                    </label>
                  </div>
                </details>
                <label className="train-textarea result-question-box">
                  <span>开放性问题</span>
                  <textarea
                    rows={4}
                    value={trainingQuestion}
                    onChange={(event) => setTrainingQuestion(event.target.value)}
                    placeholder="例如：请解释 SISSO 公式中历史项为什么重要，并和深度学习模型作对照。"
                  />
                </label>
                <button type="button" className="primary-button" onClick={explainTrainingResult} disabled={trainingBusy}>
                  <BrainCircuit size={16} />
                  {trainingBusy ? "正在生成解读" : "向 DeepSeek 提问"}
                </button>
                {!aiConfig.apiKey.trim() ? (
                  <div className="ai-message muted explain-hint">需要在 AI 辅助解读面板或本页会话配置中填写 API key 后再生成开放问答。</div>
                ) : null}
                {trainingExplanation ? (
                  <div className="ai-message success explain-block">
                    <MarkdownMath content={trainingExplanation} />
                    {trainingExplanationUsage ? (
                      <details className="usage-details">
                        <summary>接口用量</summary>
                        <pre>{JSON.stringify(trainingExplanationUsage, null, 2)}</pre>
                      </details>
                    ) : null}
                  </div>
                ) : null}
              </div>
            </section>
          </>
        ) : null}
      </div>
    );
  }

  function renderAi() {
    return (
      <div className="module-stack">
        <section className="section-grid section-grid-wide">
          <div className="panel">
            <div className="section-head">
              <h2>AI 辅助解读面板</h2>
              <p>
                这里不直接发起训练，也不做新的科研结论生成。训练结果来自本地训练控制台，本页只把已有图表、案例和公式解释得更清楚。
              </p>
            </div>

            <form className="ai-form" onSubmit={handleAiSubmit}>
              <label>
                <span>聊天接口地址</span>
                <input
                  type="text"
                  placeholder="例如：https://api.deepseek.com"
                  value={aiConfig.endpoint}
                  onChange={(event) => setAiConfig((prev) => ({ ...prev, endpoint: event.target.value }))}
                />
              </label>
              <label>
                <span>模型名称</span>
                <input
                  type="text"
                  placeholder="例如：deepseek-v4-pro"
                  value={aiConfig.model}
                  onChange={(event) => setAiConfig((prev) => ({ ...prev, model: event.target.value }))}
                />
              </label>
              <label>
                <span>API key</span>
                <div className="input-with-icon">
                  <KeyRound size={16} />
                  <input
                    type="password"
                    placeholder="仅保存在当前浏览器会话中"
                    value={aiConfig.apiKey}
                    onChange={(event) => setAiConfig((prev) => ({ ...prev, apiKey: event.target.value }))}
                  />
                </div>
              </label>
              <label>
                <span>问题</span>
                <textarea value={aiQuestion} onChange={(event) => setAiQuestion(event.target.value)} rows={6} />
              </label>
              <div className="prompt-row">
                <button
                  type="button"
                  className="prompt-chip"
                  onClick={() =>
                    setAiConfig((prev) => ({
                      ...prev,
                      endpoint: "https://api.deepseek.com",
                      model: "deepseek-v4-pro",
                    }))
                  }
                >
                  DeepSeek V4 Pro
                </button>
                {aiPrompts.map((prompt) => (
                  <button key={prompt} type="button" className="prompt-chip" onClick={() => setAiQuestion(prompt)}>
                    {prompt}
                  </button>
                ))}
              </div>
              <div className="ai-actions">
                <button type="submit" className="primary-button" disabled={aiLoading}>
                  {aiLoading ? "正在请求解释..." : "发送解释请求"}
                  <SendHorizonal size={16} />
                </button>
                <span className="safety-note">key 只保存在当前浏览器会话中，并通过本地后端代理请求 AI 接口。</span>
              </div>
            </form>
          </div>

          <div className="panel ai-context-panel">
            <div className="section-head compact">
              <h3>当前上下文</h3>
              <p>
                发送给 AI 的上下文只来自当前页面。
                {trainingContextSummary ? "已自动附带最近一次训练结果摘要。" : "当前还没有可附带的训练结果。"}
              </p>
            </div>
            <pre className="context-block">{aiContext}</pre>

            {aiError ? <div className="ai-message error">{aiError}</div> : null}
            {aiResponse ? (
              <div className="ai-message success">
                <div className="ai-message-head">
                  <BrainCircuit size={16} />
                  <strong>AI 返回结果</strong>
                </div>
                <MarkdownMath content={aiResponse} />
                {aiUsage ? (
                  <details className="usage-details">
                    <summary>调用统计</summary>
                    <pre>{JSON.stringify(aiUsage, null, 2)}</pre>
                  </details>
                ) : null}
              </div>
            ) : (
              <div className="ai-message muted">
                <Sparkles size={16} />
                <span>填写接口配置后，可以让它解释当前模块、当前案例或当前公式结构。</span>
              </div>
            )}
          </div>
        </section>
      </div>
    );
  }

  function renderModule() {
    switch (activeModule) {
      case "overview":
        return renderOverview();
      case "design":
        return renderDesign();
      case "validation":
        return renderValidation();
      case "formulas":
        return renderFormulas();
      case "train":
        return renderTrainingConsole();
      case "ai":
        return renderAi();
      default:
        return renderOverview();
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-block">
          <div className="brand-mark">
            <Atom size={20} />
          </div>
          <div>
            <h1>物理力律发现教学平台</h1>
            <p>本地演示版</p>
          </div>
        </div>

        <div className="sidebar-section">
          <span className="sidebar-label">模块导航</span>
          <nav className="module-nav">
            {navModules.map((module) => {
              const Icon = moduleIcons[module.id];
              return (
                <button
                  type="button"
                  key={module.id}
                  className={module.id === activeModule ? "module-button is-active" : "module-button"}
                  onClick={() => setActiveModule(module.id)}
                >
                  <Icon size={18} />
                  <div>
                    <strong>{module.title}</strong>
                    <span>{module.short}</span>
                  </div>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="sidebar-section sticky-summary">
          <span className="sidebar-label">当前模块</span>
          <div className="summary-card">
            <strong>{currentModule.title}</strong>
            <p>{currentModule.description}</p>
            <div className="summary-chip-row">
              <span className="summary-chip">本地网页展示</span>
              <span className="summary-chip">训练控制台</span>
              <span className="summary-chip">用户自填 key</span>
            </div>
          </div>
        </div>

        <div className="sidebar-footer">
          <GraduationCap size={16} />
          <span>建议顺序：总览 → 设计 → 案例 → 公式 → 训练 → AI。</span>
        </div>
      </aside>

      <main className="workspace">
        <header className="workspace-header">
          <div>
            <span className="eyebrow">第五部分本地训练型教学平台</span>
            <h2>{currentModule.title}</h2>
            <p>{currentModule.short}</p>
          </div>
          <div className="header-pills">
            <span className="pill">Vite + React + TypeScript</span>
            <span className="pill">FastAPI 本地训练</span>
            <span className="pill">AI 仅做方案与解释</span>
          </div>
        </header>

        <section className="workspace-body">{renderModule()}</section>
      </main>

      {figureState ? (
        <div className="figure-modal" role="dialog" aria-modal="true">
          <button type="button" className="modal-backdrop" onClick={() => setFigureState(null)} aria-label="关闭图像预览" />
          <div className="modal-card">
            <div className="modal-toolbar">
              <div>
                <strong>{figureState.title}</strong>
                <span>{figureState.caption}</span>
              </div>
              <button type="button" className="icon-button" onClick={() => setFigureState(null)} aria-label="关闭">
                <X size={18} />
              </button>
            </div>
            <img src={figureState.src} alt={figureState.title} className="modal-image" />
          </div>
        </div>
      ) : null}
    </div>
  );
}

export default App;
