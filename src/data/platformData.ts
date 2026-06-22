export type ModuleId = "overview" | "design" | "validation" | "formulas" | "train" | "ai";
export type EquationFamilyId = "inertial" | "overdamped" | "stochastic";
export type CaseId = "dusty" | "capillary" | "stochastic-demo" | "bowl";
export type FormulaCaseId = "dusty" | "capillary";

export interface NavModule {
  id: ModuleId;
  title: string;
  short: string;
  description: string;
}

export interface EquationFamily {
  id: EquationFamilyId;
  title: string;
  equation: string;
  why: string;
  target: string;
  split: string[];
  outputs: string[];
  example: string;
}

export interface MetricItem {
  label: string;
  value: string;
  numeric?: number;
  helper: string;
  tone?: "primary" | "success" | "warning" | "danger" | "neutral";
}

export interface CaseStudy {
  id: CaseId;
  title: string;
  role: string;
  level: "主要真实体系" | "教学验证体系";
  equationType: string;
  headline: string;
  summary: string;
  mainFormula: string;
  metrics: MetricItem[];
  evidence: string[];
  lessonPath: string[];
  figures: Array<{ src: string; title: string; caption: string }>;
}

export interface FormulaStage {
  title: string;
  formula: string;
  explanation: string;
}

export interface FormulaComparison {
  id: FormulaCaseId;
  title: string;
  positioning: string;
  figure?: string;
  stages: FormulaStage[];
  mapping: Array<{ label: string; closure: string; explicit: string }>;
}

export const navModules: NavModule[] = [
  {
    id: "overview",
    title: "方法总览",
    short: "先看整套研究思路，再看各模块分工。",
    description: "把前四部分形成的研究顺序压缩成一张可教学、可演示的总图。",
  },
  {
    id: "design",
    title: "设计过程",
    short: "先方程，后机制，再确定学习目标。",
    description: "展示为什么本项目不是先挑网络，而是先判断方程类型与机制分解。",
  },
  {
    id: "validation",
    title: "案例验证",
    short: "四类案例承担不同的验证职责。",
    description: "两类真实体系负责主验证，两类教学案例负责迁移展示与基础标定。",
  },
  {
    id: "formulas",
    title: "公式对照",
    short: "理论主干、现象学闭包与 SISSO 显式公式同屏对照。",
    description: "帮助读者看清楚三层公式分别在回答什么问题。",
  },
  {
    id: "train",
    title: "训练控制台",
    short: "上传轨迹或使用预置毛细场景，在本地复算目标、特征、模型和公式。",
    description: "第一版聚焦二体毛细接触前体系，展示数据体检、方案确认、同划分训练和结果解释的完整闭环。",
  },
  {
    id: "ai",
    title: "AI 辅助解读",
    short: "解释当前页面和最近训练结果，不直接发起训练。",
    description: "面向图表、公式、案例差异和训练结果摘要做自然语言解释，方便教学演示。",
  },
];

export const highLevelStats: MetricItem[] = [
  {
    label: "真实体系验证",
    value: "2 个",
    helper: "尘埃等离子体与毛细浮子共同验证这条分析顺序可以跨体系成立。",
    tone: "primary",
  },
  {
    label: "教学迁移案例",
    value: "2 个",
    helper: "朗之万型随机动力学与浅碗滚珠用于说明不同方程类型下的目标切换。",
    tone: "success",
  },
  {
    label: "闭包升级要求",
    value: "状态 + 历史",
    helper: "当静态闭式不足时，必须承认状态依赖与历史依赖的存在。",
    tone: "warning",
  },
  {
    label: "本地演示边界",
    value: "本地闭环",
    helper: "页面展示方法链，并在二体毛细场景中支持本地训练；AI 只做方案建议和结果解释。",
    tone: "neutral",
  },
];

export const methodologySteps = [
  "判定观测量、时间尺度与方程类型",
  "提取对称性、边界与隐藏自由度来源",
  "完成机制分解：pair / field-env / dissipation / memory / noise",
  "构造稳定学习目标",
  "训练物理约束模型或闭包模型",
  "进行消融、反事实和残差审计",
  "必要时升级为状态依赖或历史依赖闭包",
  "用 SISSO 压缩为显式公式",
  "用辅助解释层展示特征组贡献",
  "做跨体系验证与教学转译",
];

export const equationFamilies: EquationFamily[] = [
  {
    id: "inertial",
    title: "惯性型体系",
    equation: "m a = F_pair + F_env - γ v + ξ",
    why: "适用于尘埃等离子体这类仍需在加速度层面做分解的问题。",
    target: "优先构造弱形式加速度目标，避免直接二阶差分带来的噪声放大。",
    split: ["pair：粒子间有效作用", "field-env：环境与约束场", "dissipation：阻尼耗散", "memory：残余历史结构"],
    outputs: ["高精度动力学预测", "项级物理解读", "现象学闭包入口"],
    example: "尘埃等离子体真实轨迹",
  },
  {
    id: "overdamped",
    title: "过阻尼型体系",
    equation: "v(t) = v_ideal(r_t, c) + Δv(H_t)",
    why: "适用于毛细浮子这类速度主干比二阶加速度更稳定的真实实验。",
    target: "先恢复理论主干，再把历史与条件结构写入残差闭包。",
    split: ["ideal backbone：理论主干", "memory：短时历史", "condition：试次与相位差异", "env：局部结构与边界"],
    outputs: ["理论主干 + 历史修正", "跨轨迹泛化验证", "显式残差公式"],
    example: "毛细浮子真实实验",
  },
  {
    id: "stochastic",
    title: "随机型体系",
    equation: "dx = μF dt + √(2D) dW",
    why: "适用于教学中说明噪声主导体系不能硬套单一确定性力律。",
    target: "从瞬时响应切换到漂移统计量与扩散刻画。",
    split: ["drift：平均趋势", "noise：随机扩散", "memory：若存在滞后", "env：背景势场"],
    outputs: ["已知真值对照", "随机目标构造示例", "教学可视化入口"],
    example: "朗之万型随机动力学模拟",
  },
];

export const caseStudies: CaseStudy[] = [
  {
    id: "dusty",
    title: "尘埃等离子体真实数据",
    role: "复杂真实体系中的主验证对象",
    level: "主要真实体系",
    equationType: "惯性型 / 弱形式加速度目标",
    headline: "最适合展示“先做机制分解，再做闭包，再做解析压缩”的完整研究顺序。",
    summary:
      "在这个体系里，真实三维轨迹中同时叠加了屏蔽相互作用、环境约束、层位破缺、阻尼和短时历史结构。原始深度学习路径负责从轨迹中识别复杂有效动力学，现象学闭包负责把这些结构组织成可生成、可解释的状态空间表达，而 SISSO 负责把高精度闭包整理成显式四机制公式。",
    mainFormula: "a_i(t) = T1_i + T2_i + T3_i + T4_i",
    metrics: [
      {
        label: "扩展物理 SISSO",
        value: "R² = 0.993873",
        numeric: 0.993873,
        helper: "高精度显式公式，适合作为第三部分的正式解析结果。",
        tone: "primary",
      },
      {
        label: "紧凑物理 SISSO",
        value: "R² = 0.989552",
        numeric: 0.989552,
        helper: "更短公式仍然保持很高精度，适合答辩表达。",
        tone: "success",
      },
      {
        label: "严格四描述符",
        value: "R² = 0.948509",
        numeric: 0.948509,
        helper: "说明不能过度压缩成几个原子式，否则会损失真实结构。",
        tone: "warning",
      },
      {
        label: "trajectory ceiling",
        value: "R² = 0.999923",
        numeric: 0.999923,
        helper: "只作为信息上界，不作为正文主公式。",
        tone: "neutral",
      },
    ],
    evidence: [
      "真实轨迹中识别出非互易作用、粒径相关屏蔽长度和偏离经典标度的电荷规律。",
      "单一静态 pair law 无法覆盖真实窗口，必须升级为状态依赖、历史依赖的现象学闭包。",
      "SISSO 四机制公式与现象学闭包逐项对应，说明解析压缩并没有推翻前述模型。",
    ],
    lessonPath: [
      "先看方程与对称性，理解为什么 z 方向破缺会进入输入空间。",
      "再看闭包升级，理解为什么不能只保留静态二体项。",
      "最后看四机制公式，理解解析压缩如何重新发现同样的结构分工。",
    ],
    figures: [
      {
        src: "/figures/dusty_screening.png",
        title: "粒径相关屏蔽长度结果",
        caption: "说明显式公式与闭包模型都需要保留状态调制项，而不是只保留单一固定参数。",
      },
      {
        src: "/figures/dusty_charge.png",
        title: "气压相关电荷标度结果",
        caption: "展示模型最终必须能够落到具体物理量，而不仅仅停留在预测精度上。",
      },
    ],
  },
  {
    id: "capillary",
    title: "毛细浮子真实实验",
    role: "跨真实桌面实验的主验证对象",
    level: "主要真实体系",
    equationType: "过阻尼型 / 速度主干目标",
    headline: "验证这套分析顺序不仅适用于前沿等离子体问题，也能迁移到可教学、可复现的真实实验。",
    summary:
      "毛细浮子体系具有清楚的理论主干，可以由 Bessel 函数主导的毛细吸引近似给出；但真实轨迹中同样存在释放初态、流体历史、界面松弛和局部结构影响，因此最终可学习对象不是单一静态 v(r)，而是“理想主干 + 短时历史修正”的有效闭包。深度学习和 SISSO 两条路径最终都收敛到这一结构。",
    mainFormula: "v_app(t) = v_ideal(r_t, c) + Δv(H_t)",
    metrics: [
      {
        label: "MemoryPairNet",
        value: "R² = 0.968976",
        numeric: 0.968976,
        helper: "严格整轨迹留出条件下仍然稳定，说明历史结构可迁移。",
        tone: "primary",
      },
      {
        label: "显式 SISSO 6 项式",
        value: "R² = 0.993295",
        numeric: 0.993295,
        helper: "保留理论项和历史项的代表性显式公式，是第四部分的关键解析结果。",
        tone: "success",
      },
      {
        label: "StaticPairNet 对照",
        value: "R² = -0.845382",
        numeric: -0.845382,
        helper: "只看当前距离的静态网络在严格留出下失效，说明单一静态 v(r) 不足。",
        tone: "danger",
      },
      {
        label: "static_siiso_4 对照",
        value: "R² = -0.484102",
        numeric: -0.484102,
        helper: "纯静态显式公式同样失效，支持“理论主干 + 历史修正”的写法。",
        tone: "warning",
      },
    ],
    evidence: [
      "稳定窗口筛选后，二体接近过程确实存在高精度理论主干。",
      "严格跨轨迹留出显示：同距不同速是真实历史依赖，而不是偶然噪声。",
      "SISSO 代表公式同时保留距离项、历史项和条件调制项，与物理直觉一致。",
    ],
    lessonPath: [
      "先看理想毛细主干从哪里来。",
      "再看为什么静态模型在跨试次验证下会失效。",
      "最后看显式历史项如何把理论、神经网络和解析压缩连起来。",
    ],
    figures: [
      {
        src: "/figures/capillary_pairlaw.png",
        title: "稳定窗口与高精度二体主干",
        caption: "说明理论主干并没有被否定，而是需要先筛出稳定窗口才能清楚显现。",
      },
      {
        src: "/figures/capillary_dl_r2.png",
        title: "深度学习模型性能对照",
        caption: "真正关键的不是随机切分高分，而是整轨迹留出条件下谁还能保持泛化能力。",
      },
      {
        src: "/figures/capillary_history.png",
        title: "历史依赖与物理解读",
        caption: "展示网络并非在替代理论，而是在读出理想主干之上的历史修正。",
      },
      {
        src: "/figures/capillary_sisso.png",
        title: "SISSO 显式公式发现结果",
        caption: "说明显式公式同样会主动保留历史项，而不是只保留静态距离项。",
      },
    ],
  },
  {
    id: "stochastic-demo",
    title: "朗之万型随机动力学模拟",
    role: "随机体系的教学入口",
    level: "教学验证体系",
    equationType: "随机型 / 漂移-扩散统计目标",
    headline: "告诉读者：噪声主导问题不能硬套单一确定性力律。",
    summary:
      "这个模块不承担新的科研结论，而是用于教学演示：当体系中的漂移项与噪声项同样重要时，学习目标必须从瞬时力或瞬时速度改写为条件漂移和扩散统计量。它帮助学生理解第五部分中的“先判定方程类型，再设计目标”的原则。",
    mainFormula: "dx = μF(x)dt + √(2D)dW",
    metrics: [
      {
        label: "已知真值",
        value: "可直接对照",
        helper: "漂移项和扩散项都可以用生成参数直接检查。",
        tone: "primary",
      },
      {
        label: "目标构造",
        value: "统计漂移 + 扩散",
        helper: "重点不是换更复杂网络，而是换正确目标。",
        tone: "success",
      },
      {
        label: "角色定位",
        value: "教学迁移",
        helper: "只承担方法说明职责，不冒充真实实验主结论。",
        tone: "neutral",
      },
    ],
    evidence: [
      "用带真值的模拟轨迹说明：不同方程类型会改变目标构造方式。",
      "漂移-扩散表述天然要求把噪声从确定性项中分离出来。",
      "非常适合做教学界面中的控制变量演示。",
    ],
    lessonPath: [
      "先看噪声如何进入方程。",
      "再看为什么学习目标要改成统计量。",
      "最后对照已知真值，理解迁移的是方法，而不是某个固定模型名。",
    ],
    figures: [
      {
        src: "/figures/fig5_4.png",
        title: "四体系验证矩阵",
        caption: "这个教学案例在矩阵中承担的是随机目标构造入口，而不是真实实验主验证。",
      },
    ],
  },
  {
    id: "bowl",
    title: "浅碗滚珠中心势教学验证",
    role: "已知势场与阻尼标定基线",
    level: "教学验证体系",
    equationType: "低维势场 / 基础标定",
    headline: "用结构清楚的体系先建立“不会学错简单物理”的直觉。",
    summary:
      "浅碗滚珠并不承担新物理发现任务，它的价值在于提供一个高可见率、已知势场较清楚、便于做微分和阻尼标定的教学案例。通过这个对象，读者可以先理解中心势恢复与阻尼分离，再进入更复杂的真实体系。",
    mainFormula: "m r¨ = -k r - c r˙ + ξ_nl(r)",
    metrics: [
      {
        label: "x 分量基线",
        value: "R² ≈ 0.842",
        numeric: 0.842,
        helper: "可作为已知势场恢复的教学下界。",
        tone: "primary",
      },
      {
        label: "y 分量基线",
        value: "R² ≈ 0.897",
        numeric: 0.897,
        helper: "说明简单体系更适合先练习微分、滤波与阻尼估计。",
        tone: "success",
      },
      {
        label: "教学友好性",
        value: "可见率高",
        helper: "适合作为平台中的基础引导案例。",
        tone: "neutral",
      },
    ],
    evidence: [
      "已知势场的意义不在于新发现，而在于建立可靠的标定感。",
      "高可见率和较简单结构，适合演示预处理与参数拟合步骤。",
      "它承担的是基础验证职责，而不是与真实复杂体系同强度的证据。",
    ],
    lessonPath: [
      "先看中心势主干恢复。",
      "再看阻尼与非线性修正如何分离。",
      "最后与毛细和尘埃案例对照，理解复杂度是如何上升的。",
    ],
    figures: [
      {
        src: "/figures/fig5_2.png",
        title: "从方程到分支设计",
        caption: "浅碗滚珠适合用来讲清楚最基础的“先判定方程，再设计目标”的顺序。",
      },
    ],
  },
];

export const formulaComparisons: FormulaComparison[] = [
  {
    id: "dusty",
    title: "尘埃等离子体：从通用动力学骨架到四机制主公式",
    positioning: "适合展示：理论并非完整已知，因此必须从机制分解、现象学闭包再走到解析压缩。",
    figure: "/figures/fig3_4.png",
    stages: [
      {
        title: "通用动力学骨架",
        formula: "m a = F_pair + F_env - γ v + ξ",
        explanation: "先给出 pair、环境、阻尼和残差的职责边界，而不是直接假设唯一势函数。",
      },
      {
        title: "现象学闭包",
        formula: "a_eff(t) = pair(r, z, s) + env(x, y, z, s) + memory(h_t)",
        explanation: "第二部分把深度学习读出的复杂结构组织为状态依赖、历史依赖的有效闭包。",
      },
      {
        title: "SISSO 四机制公式",
        formula: "a_i(t) = T1_i + T2_i + T3_i + T4_i",
        explanation: "第三部分将高精度闭包重新整理成瞬时骨架、状态调制、垂直修正和短时记忆四机制。",
      },
    ],
    mapping: [
      { label: "pair 主体", closure: "screened pair + wake 修正", explicit: "T1 + T3" },
      { label: "环境与约束", closure: "env(x, y, z, s)", explicit: "T1 的 trap/damping + T2" },
      { label: "层位与非互易", closure: "vertical/layer dependence", explicit: "T2 + T3" },
      { label: "短时历史", closure: "memory(h_t)", explicit: "T4" },
    ],
  },
  {
    id: "capillary",
    title: "毛细浮子：从理论主干到显式历史修正",
    positioning: "适合展示：理论主干已经知道，但真实轨迹依然需要历史修正才能被解释完整。",
    stages: [
      {
        title: "理论主干",
        formula: "v_ideal(r,c) = A_c K1(r/l_eff) + b_c ≈ A_c exp(-r/l_eff)/sqrt(r) + b_c",
        explanation: "由小斜率液面近似和毛细相互作用渐近式给出，是第四部分的理论起点。",
      },
      {
        title: "有效闭包",
        formula: "v_app(t) = v_ideal(r_t,c) + Δv(H_t)",
        explanation: "真实轨迹中的同距不同速，要求把界面松弛、流体历史与释放条件写进残差闭包。",
      },
      {
        title: "SISSO 代表项式",
        formula: "v̂ = c1·dr_last_speed + c2·prev_speed_lag3 + c3·exp(-r/l)/sqrt(r) + c4·condition_x_phase + …",
        explanation: "显式公式会同时保留理论距离项、历史速度项和条件调制项。",
      },
    ],
    mapping: [
      { label: "理论毛细主干", closure: "v_ideal(r_t,c)", explicit: "exp(-r/l)/sqrt(r), K1 类项" },
      { label: "距离历史", closure: "Δv(H_t) 中的几何记忆", explicit: "dr_last_speed, approach_from_r_lag*" },
      { label: "速度历史", closure: "Δv(H_t) 中的流体历史", explicit: "prev_speed_lag3, prev_speed_slope, prev_speed_std" },
      { label: "条件调制", closure: "试次与释放相位差异", explicit: "condition_x_phase, condition_x_prev_mean" },
    ],
  },
];

export const aiPrompts = [
  "请用教学口吻解释当前模块在回答什么问题。",
  "比较尘埃等离子体与毛细浮子两个真实案例的共同结构。",
  "解释为什么这里强调先判定方程类型，再决定网络结构。",
  "把当前公式拆成逐项物理含义，控制在 6 句话以内。",
];

export const moduleContexts: Record<ModuleId, string> = {
  overview:
    "当前模块是方法总览。重点是说明整套路径由方程建模、机制分解、物理约束学习、现象学闭包、SISSO 解析压缩、跨体系验证和教学展示构成。",
  design:
    "当前模块是设计过程。重点是说明为什么要先判断动力学方程与目标构造，再决定输入空间和分支职责。",
  validation:
    "当前模块是案例验证。重点是区分真实体系主验证与教学体系迁移验证，并说明每个案例各自承担的职责。",
  formulas:
    "当前模块是公式对照。重点是比较理论主干、现象学闭包与 SISSO 显式公式的角色分工。",
  train:
    "当前模块是训练控制台。重点是说明二体毛细接触前体系如何从 CSV 或预置数据进入数据体检、目标构造、特征算符、深度学习训练和 SISSO 显式公式搜索。",
  ai:
    "当前模块是 AI 辅助解读。重点是解释页面中已有图表和公式，不得扩展为新的科研结论。",
};
