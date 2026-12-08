# Blind-100 v2 评测标尺与 R2 求解器解耦设计规格（Mode C · 修订定稿）

- **日期**：2026-12-08（已吸收 Codex 对抗评审全部 8 项阻塞修复）
- **状态**：待人工审阅与批准（Pre-Implementation Design Spec）
- **证据底座**：[r2-modeling-and-benchmark-survey.md](file:///C:/Users/guff/Desktop/gongtu-v2/docs/research/r2-modeling-and-benchmark-survey.md)（`E1`–`E16`）、[mode-d-r2-eval-audit-summary.md](file:///C:/Users/guff/Desktop/gongtu-v2/.codex-tasks/mode-d-r2-eval-audit-summary.md)、[mode-d-v2-r1-audit-summary.md](file:///C:/Users/guff/Desktop/gongtu-v2/.codex-tasks/mode-d-v2-r1-audit-summary.md)、[mode-c-decouple-contracts-summary.md](file:///C:/Users/guff/Desktop/gongtu-v2/.codex-tasks/mode-c-decouple-contracts-summary.md)、[mode-c-spec-review-summary.md](file:///C:/Users/guff/Desktop/gongtu-v2/.codex-tasks/mode-c-spec-review-summary.md)
- **已锁定的作用域与铁律（用户确认 `A1`–`A4`）**：
  1. 同时涵盖**「契约/评测/Blind-100 v2 三档标尺」**与**「R2 求解器核心解耦与校验漏洞修复」**；**严禁修改 `src/gongtu_v2/solvers/descriptive/` 下任何 R1 求解器代码**，R1 扩展题型真值完全在 `scripts/generate_blind_100_v2.py` 与可选契约字段内构建。
  2. `Blind-100 v2` 在单一主集内按 **`60 Clean / 25 A 档微残差 / 15 B 档有框 3×3 透视`** 分层（全家族均有退化，无 0 退化盲区），并在评测报告强制分档统计 `clean / tier_a / tier_b`（同时保留旧 `clean / scan_degraded` 兼容口径）。
  3. 严禁修改 `data/blind_100/`（v1）、`data/eval/blind_18/`、`data/eval/final_exam/`（含 `app/grading/`）；R2 60 题采用与 `training/synth_chinese_cad.py` 及 `Blind-18` 完全隔离的 10 个独立 `held_out_family` 构型。
  4. 合入 R1 内部「归一化图形 ROI `pHash > 6` + 参数间距 + 构型签名」去重、4 项 Scorer 诊断增强与 `config.py` `qwen4-max` 默认值清理，100% 向后兼容旧报告与 `tests/unit/`。

---

## 一、总体架构、Live 坐标闭环与单向依赖边界（Architecture）

为消除「`summary_html → orchestrator → scorer/llm`」循环依赖、`eval_blind_18.py` 重复判分、B 档透视断链及 R2 校验/精修耦合，仓库按严格**单向依赖分层**改造：

```mermaid
flowchart LR
    R["0. Dependency-Light Route Registry<br/>eval/routes.py"] --> S["1. Contracts & Config<br/>contracts.py / config.py / sandbox_schema.py"]
    R --> O["Orchestrator & Live Rectify/Inverse<br/>vision/deskew.py -> orchestrator.py"]
    R --> H["Detailed & Active HTML Renderers<br/>scorer.py:_write_summary & summary_html.py"]
    S --> R2["2. Decoupled R2 Stack<br/>sandbox/worker -> line_style/verifier -> pipeline"]
    S --> E["3. Unified Scorer & Adapter<br/>grading_adapter.py -> eval/scorer.py"]
    S --> B2["4. Blind-100 v2 Builder & Oracle<br/>dedup_check.py + generate_blind_100_v2.py"]
    B2 --> E
    O --> E
```

### 1.1 Live Tier-B 端到端坐标流（`engineering_px → rectified_px → problem_px`）`[Bound: E13, Review #1]`
1. **整页一次透视矫正（`vision/deskew.py`）**：
   - 新增有框四点矩形外框检测与 3×3 `Homography` 估计（`estimate_page_rectification()`）：当检出完整矩形纸张边界（梯形内角 $\in [45^\circ, 135^\circ]$ 且面积占画幅 $\ge 25\%$）时使用 `cv2.warpPerspective` 展平为规范页坐标，返回 `PageRectification(image, M_rect, M_inv, rect_kind="homography"|"affine")`；
   - 未检出矩形框时回退既有 `0.3°–5°` `OX/OZ` 仿射旋正（`>5°` 无框仍记 `excessive_skew`，不编造透视）；
   - `M_inv`（3×3 行优先齐次矩阵）严格表示**`rectified_px → problem_px`**。
2. **双路统一在矫正页上求解（`orchestrator.py`）**：
   - 将矫正后的整页送入未改动的 R1 求解器与 R2 求解器；`utils/coords.py` 与 `adapters/lesson_builder.py` 因已通过 `RenderFrame.apply()/inverse()` 工作，自动无缝继承 3×3 投影能力（无需改动 R1 求解器）。
3. **落盘前统一左乘 `M_inv` 回原图坐标（含叠图与纸面圆弧）**：
   - `orchestrator.py` 在返回前将 `M_inv` 左乘合成至 **`candidates` 与 `alternative_candidates` 的全部 `RenderFrame`**、R1 `steps/traces` 像素字段（扩展 `deskew.py` 对纸面 `arcs` 的控制点/参数域透视变换与弦高重采样）；
   - `orchestrator.py:155` 在原图坐标系渲染 R2 `render_diagnostic_overlay()` 时，会调用 `verifier.py:440` `_metrics()` 构造裁片局部坐标与 `line_style.py:75` 采样投影；因此同步升级：(a) `RenderFrame.translate(-bx, -by)`（左乘平移矩阵同时变换 2×3 与 3×3 `homography`，不再只截断改写 `matrix`）；(b) `verifier._mapped()` 与 `line_style.py` 统一改用 `RenderFrame.apply()`，确保原图叠图极性段严格对齐（仅受保护的 `app/grading/registration.py` 维持纯仿射护栏）。

---

## 二、核心组件与接口契约（Components & Contracts）

### 2.1 契约与配置升级（`eval/routes.py`, `contracts.py`, `config.py`, `sandbox_schema.py`）`[Bound: Review #1, #2, #6, #8]`
- **`eval/routes.py`**（无重依赖新模块）：唯一持有 `EXAM_ROUTES`、路由中文标签及共享数据集常量；`orchestrator.py`、`eval/scorer.py`、`eval/summary_html.py` 统一从中导入，彻底打破循环依赖并保住 `--score-only` 禁止导入 `gongtu_v2.llm` 的进程守卫。
- **`RenderFrame`（`contracts.py`）**：
  - 保留既有 6 系数仿射字段 `matrix` 与默认 `v1_affine` 行为不变；
  - 新增可选 `homography: list[float] | None = None`（行优先 9 浮点数，`engineering_px → problem_px`，强制校验 `|h[8]| > 1e-8` 后**唯一按 $h_8$ 归一化使 $h_8 = 1.0$**，消除 `H` 与 `-H` 符号二义性）与 `frame_version: Literal["v1_affine", "v2_homography"] = "v1_affine"`；
  - `apply()` / `inverse()` / `compose_left(M_3x3)` 在 `homography` 非空时走齐次除法；纯仿射消费者（`app/grading/registration.py`、`deskew` 纯仿射旧路径）若收到非空 `homography` 必须显式抛出 `ValueError`，严禁静默截断（`verifier._mapped()` 随 `apply()` 升级同步支持 3×3）。
- **`Curve2D`（`contracts.py`）**：新增可选 `branch_sign: Literal[-1, 1] | None = None`，保留圆锥折线分支真值元数据。
- **`SolveResult` / `SandboxResponse`（`contracts.py`, `sandbox_schema.py`）**：
  - **保留所有既有 `SolveStatus` 枚举值语义不变**；
  - 新增可选 `failure_stage: FailureStage | None = None`（8 个有限标签：`input_routing`, `registration_deskew`, `draft_parse_ast`, `sandbox_timeout_transport`, `brep_kernel`, `hlr_projection`, `verifier_polarity`, `export_postcheck`）；`SandboxResponse`（`extra="forbid"`）同步加该可选字段并保持父子进程联动更新；
  - 新增可选 `alternative_candidates: list[SolveCandidate] = Field(default_factory=list)`：`candidates[0]` 永远保留系统最终选定解，`alternative_candidates` 仅承载 `pipeline.py` 额外保留的互异候选用于 `candidate_spread` 诊断，确保 `Final-17` 与 `lesson_builder` 行为零漂移。
- **`AppConfig`（`config.py`）**：将 `fast_vlm_model` 与 `strong_vlm_model` 默认值更新为 `"qwen4-max"`，同步更新 `tests/unit/test_contracts_and_config.py` 默认断言并保留 `.env`/环境变量覆盖测试。

### 2.2 R2 求解器核心解耦与 4 处漏洞修复（`solvers/solid/` + `orchestrator.py`）`[Bound: E2, E3, E4, Review #5, #6]`

1. **沙盒阶段归因与多实体拒绝（`sandbox.py`, `worker.py`）**：
   - `sandbox.py` 负责标记超时、OOM 与进程通信失败为 `sandbox_timeout_transport`；
   - `worker.py` 负责精准区分 `draft_parse_ast`、`brep_kernel`、`hlr_projection`、`export_postcheck`；
   - **多实体显式拒绝（在入榜前拦截）**：从 Workplane 全部栈对象提取并展平所有独立 B-Rep 实体（遍历 `result.vals()` / `result.solids().vals()`，而非仅检查单一 `.val()`）；默认单零件模式下若总 `solid_count != 1`，直接返回 `status=KERNEL_FAILED`（`failure_stage="brep_kernel"`, `reason="multi_solid_unsupported"`），严禁带多个碎块作为 `SOLVED` 进入 Verifier。
2. **极性校验与低长度/`insufficient` 漏洞修复（`line_style.py`, `verifier.py`）** `[Bound: E3, Review #5]`:
   - **12 px 统一阈值与非对称证据规则**：将 `min_style_span_px` 从 `24.0` 降至 `12.0`，并同步应用于初始边净长与遮挡裁剪后的有效采样段（`usable_len >= 12.0`）。在干净无干扰支撑区：任何长度 `>= 12 px` 的连续实线墨迹即可直接触发 `dashed_on_solid`；而判定 `solid_on_dashed` 仍须满足虚线周期与间隙证据（`k_gap >= 2` 且 `rho in [0.25, 0.78]`），防止偶发断墨误杀。
   - **实虚线长度全持久化与零证据终局判据**：`ViewChamferMetrics` 序列化保留 `checked_length_px`、`solid_on_dashed_px`、`dashed_on_solid_px` 及 `style_evidence_status: Literal["checked", "insufficient", "not_applicable"]`。当视图存在净长 `>= 12 px` 的预测投影边但 `checked_length_px == 0` 时置 `style_evidence_status="insufficient"`：**强制置 `report.passed = False`（同时阻塞第 0 轮早停与末轮 `pipeline.py:353` 判为 `candidate_consistent`，终局降为 `PARTIAL` 并记 `failure_stage="verifier_polarity"`）**，且在候选排序中施加 `×0.95` 惩罚系数使通过实虚校验的候选胜出；仅总边均 `< 12 px` 的极小图置 `"not_applicable"`，不触发拦截。
3. **半已知视图（`partial_known_views`）防虚增与兼容规则（`verifier.py`, `line_style.py`）** `[Bound: Review #5]`:
   - 保持对“无墨迹待补全区域（`dist_to_obs > tau`）”内合法新增补漏线的豁免（满足 `tests/unit/test_verifier.py:132-152` 在单边/开放轮廓下补全外框仍拿 `1.0` 的契约）；
   - 同时对 `partial_known_views` 施加条件性精密收敛约束：(a) 仅当观测墨迹本身构成闭环或高闭合外包络（`obs_outer_closure_ratio >= 0.85`）时，才启用外环精度门禁（`outer_precision_coverage >= 0.92` 且 `outer_recall_coverage >= 0.95`）；当观测图本身仅含片段/开环（如 `test_verifier.py:132`）时显式标记 `partial_support_mode="open_ink_exempt"`，免除外环闭合精度惩罚，保留既有排序；(b) 全程开启 `dashed_on_solid` 检测；(c) 在观测到明确孤立周期虚线（`k_gap >= 2` 且非共线缺口延拓段）区间内开启 `solid_on_dashed` 检测。
4. **`patch_features` 外轮廓固定帧后验与多候选保留（`pipeline.py`）** `[Bound: E2, E4, Review #6]`:
   - 拼接 `patch_features` 代码并跑完沙盒后，**严禁按补丁自身重拟合的新帧蒙混过关**——必须在**被锁定基线候选（`locked_base_frame`）的同一固定坐标系下**投影对比补丁 HLR 与基线 HLR 的外轮廓重合度（外环 Recall/Precision $\ge 0.95$ 且外环 `p90 <= tau`）；若超限，以 `failure_stage="export_postcheck"`（`reason="patch_envelope_violated"`）直接拒收并触发回退 `full` 全量精修。
   - 保留至多 `K = 4` 个互异可用候选存入 `alternative_candidates`（同步持久化 `selected_attempt_id` 与 `selected_overlay_path` 适配 `draft_N/` 目录）；每个尝试在 `refinement_history` 记入自身 `attempt_stage`，终局按「选中候选终局失败原因 → 最优合法候选校验未达标原因 → 末轮失败阶段」汇聚为 `SolveResult.failure_stage`。

### 2.3 统一离线 Scorer 与 4 项诊断增强（`grading_adapter.py`, `eval/scorer.py`, `scripts/eval_blind_18.py`）`[Bound: E3, Review #2, #3, #4]`

1. **三套明确判分档位与去重 `eval_blind_18.py`**：
   - 将曲线/点位评分核心收归 `scorer.py`，参数化暴露 3 套配置档案（Profile）：(a) **`blind_18_legacy`**（由 `scripts/eval_blind_18.py` 包装器调用：保持 `distance_tol_mm = 0.05`、`require_scale_evidence = False`、支持按旧 `subtask_id` 回退检索 `text_answers`，并输出 `model_overlay.png` 与 `overlay_scored.png`）；(b) **`blind_18_package`**（包内 `scorer.py` 对 `blind_18` 维持 `distance_tol_mm = 0.25` 与 `require_scale_evidence = True`）；(c) **`blind_100_v2`**（`distance_tol_mm = 0.25`、`require_scale_evidence = True`，启用全套新槽位、三档统计与 4 项诊断）。
   - **直接改造当前 CLI 实际调用的 `scorer.py:_write_summary()`** 输出含 `failure_stage` 表、`clean/tier_a/tier_b` 分档、`selected_grade` vs `reference_best_grade` 与 `candidate_spread` 警告的汇总 HTML；同时修改 `summary_html.py` 在保持仅支持 `qNN` 明细页、通过 `routes.py` 断循环的基础上，优先按 `validation.selected_overlay_path` 查找选中候选叠图（回退根目录 `overlay_round_*.png`）。
2. **3×3 Homography 安全校验与解析圆锥曲线重采样（`scorer.py:valid_frame`, `grading_adapter.py`）**：
   - `valid_frame(frame, source_bounds)` **必须在投影变换任何图元之前调用**（不合法即返回 `status="unregistered"`、`failure_stage="registration_deskew"`）；
   - 校验项目：(1) 9 个有限浮点且 `|h[8]| > 1e-8`（唯一归一化使 `h[8] == 1.0`）；(2) 用工程坐标源域包围盒中心与半宽/高、及其投影目标域包围盒作 **Hartley 归一化**后，归一化单应矩阵条件数 `cond(H_norm) < 50.0`；(3) 在工程源域 4 角点 + 中心共 5 点校验齐次分母 `w(x,y) > 1e-4`、**局部雅可比行列式 `det(J)` 非零且 5 点符号一致**（兼容标准工程图到像素坐标的 Y 轴翻转 `det < 0`，仅拒绝折叠与退化自交），且正逆往返误差 `<= 1e-3 px`。
   - **解析曲线参数域重采样与先去重后加密**：在 `registered_paths()` 中，先按 `(source_id, kind, role, endpoints)` 去重 HLR 伴随线段，再对解析几何曲线（`circle`、`arc`、`ellipse`）在角度/参数域 $t$ 内按变换后 **像素弦高误差 `<= 0.5 px`** 自适应采样；无解析参数曲线保持已有密集顶点。
3. **Blind 拒识与扩展槽位契约（`scorer.py`）**：
   - 除 `geometry_view` 与 `text_fill` 外，扩展支持 `construction_trace`（通过 `grading_adapter` 提取 `steps` 辅助线）、`visibility_transition`（按可见性分段的实虚线，分支唯一性直接由 `top`/`left` 输出几何中轮廓交点两侧的 `solid`/`dashed` 分布区分，不强制未改动的 R1 `bridge.py` 填入 `Curve2D.branch_sign`）与 **`scale_refusal`（`expected_status="blocked_scale"`, `requires_scale=True`）**。
   - **拒识判分红线**：对预期 `blocked_scale` 题（如未印刷标尺的逆向距离题），(1) `SolveResult` 缺失/为空或 `status != "blocked_scale"` 直接判 `fail`；(2) 若任何 `requires_scale` **答案字段**（`SolveCandidate.text_answers[slot_id/fill_slot]` 或待求点 `K/H` 目标坐标/几何输出）包含捏造的毫米数值或求解坐标，判 `fail`（**允许 `symbolic.distance_mm` 等题干已知输入条件保留原始毫米数值**）；(3) 其余不依赖标尺的独立几何子槽照常计分。报告同时输出总分 `pass_rate`（含该题共 100 题）、`solvable_pass_rate`（99 题）与 `refusal_pass_rate`（1 题）。
4. **4 项诊断增强（全部作为附加字段，不破坏历史 `grade` / `by_scan`）**：
   - **红蓝黄 Diff 叠图**（`overlay_scored.png` 与 `diff_overlay.png`）：基于配准后原图空间的目标视图真值 vs 预测线对比直接绘制：**绿**=命中（`<=5px`）、**红**=GT 漏/错段（`>5px`）、**蓝**=预测多余段（`>5px`）、**琥珀黄**=空间在 `5px` 内但实虚线画反的段（**必须在已知墨迹 `5px` 豁免过滤前执行交叉极性检测**）。
   - **像素误差分位数与线型混淆率**：`grade_view()` 补充 `p50_error_px`、`p90_error_px`、`max_error_px`、`polarity_mismatch_px` 及 `polarity_mismatch_ratio`。
   - **8 类有限 `failure_stage` 统计表**：`eval_report.json` 顶层与 `_write_summary()` HTML 顶部展示 8 类阶段归因计数与柱状分布。
   - **双口径得分与 `candidate_spread` 警告**：`grade_result()` 保留历史 `grade`（选定解 vs 兼容聚合），同时新增 `selected_grade`（严格按 `candidates[0]` 评分）、`reference_best_grade`（候选池理论最高）、`candidate_count`、`candidate_spread`（候选池 `max - min`）及 `candidate_spread_warning`（`>= 0.15` 触发）。

---

## 三、`Blind-100 v2` 100 题精确蓝图（Schema `blind-100-v2`）

独立输出目录：`data/blind_100_v2/`；生成器：`scripts/generate_blind_100_v2.py`。

### 3.1 全局分档配额（`60 Clean / 25 Tier A / 15 Tier B`）

| 路线 | 题数 | Clean | Tier A（`±1°–4°` 旋转 + `0.97–1.00` 缩放 + 亮度渐变 + 轻噪点） | Tier B（`5°–25°` 3×3 Homography + 完整矩形纸张边框） | 覆盖铁律 |
| --- | :-: | :-: | :-: | :-: | --- |
| **R1** | **40**（8×5） | **24** | **8**（每家族 1 题） | **8**（每家族 1 题） | 8/8 家族 Clean/A/B 三档全覆盖 |
| **R2** | **60**（10×6） | **36** | **17**（每家族 1–2 题） | **7**（分布于柱/锥/棱柱/相贯/复合/补漏） | 10/10 家族 0 退化盲区 |
| **合计** | **100** | **60** | **25** | **15** | **零无框大压扁，B 档四角边距 `>= 16px`** |

### 3.2 R1 40 题独立真值蓝图（不改动 R1 求解器）`[Bound: E13, E14, E15, E16, Review #4]`
所有 R1 题真值均由 `generate_blind_100_v2.py` 内独立解析几何构造器直接生成投影/圆弧/文字/步骤真值：
1. `r1_line_transversal`（5）：过点作直交线 + `steps` 作图辅助迹线（`construction_trace`）。
2. `r1_plane_intersection_special`（5）：2 题三角×三角 + 1 题三角×四边（`q07`） + **2 题水平圆盘×正垂面三角形**（`q13` 构型，独立计算圆盘弦与三角形平面精确交线投影及隐藏圆弧真值）。
3. `r1_coplanar_completion`（5）：多边形共面补顶点 + 水平线 `trace` 槽位。
4. `r1_equal_length_lines`（5）：等长相交线 + 主/俯/左三视图对齐检验。
5. `r1_equilateral_in_plane`（5）：2 题铅垂面 + **3 题一般位置平面双解法构造**（真值含双分支可选标定与指定分支法槽位）。
6. `r1_point_plane_distance`（5）：2 题正向带标尺 + 2 题逆向带标尺求点 + **1 题无标尺 `expected_status="blocked_scale"`**（省略标尺，测试诚实拒识）。
7. `r1_polyhedron_projection`（5）：四面体/截切五面体补视图 + **4–5 个线面位置分类 `text_fill` 槽位**。
8. `r1_cone_surface_polyline`（5）：1 题俯/左给点（`b08`） + 2 题竖直圆锥过轮廓素线前后分支切换（`b09`） + **2 题水平轴圆锥先水平后竖直折线分段实虚切换**（`q04`，通过 `top`/`left` 输出中轮廓转折点两侧的实虚分段几何唯一判别切换分支，`Curve2D.branch_sign=±1` 仅作 GT 与离线回放元数据，不要求未改动的 R1 求解器产出）。

### 3.3 R2 60 题独立 `held_out_family` 蓝图（10 族 × 6 题，严禁与 `synth_chinese_cad` / `Blind-18` 重合）`[Bound: E1, E5, E7, Review #7]`

**全集缺失视图配比精确配平为 `15 Front (25%) / 21 Top (35%) / 24 Left (40%)`**，所有家族强制声明**必选布尔构造特征签名**与**禁止近邻模板**：

| # | R2 家族 ID（`split_type="held_out_family"`） | 题数 (F/T/L) | 必选特征与布尔签名（`synth_chinese_cad` 零复用） | 禁止近邻模板 |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `v2_hex_prism_bevel_bore` | 6 (2/2/2) | 正六/八棱柱拉伸 + 单侧正垂斜截 + 正交矩形横贯槽与非中心阶梯孔 | 禁用四角矩形棱柱 `stepped_chamfer_prism` |
| 2 | `v2_truncated_cone_notch` | 6 (1/3/2) | `extrude`/`revolve` 完整圆锥台 + 正垂斜截产生双曲/抛物轮廓 + 水平平台切口 | 禁用棱锥/直立圆柱槽 |
| 3 | `v2_hollow_pipe_saddle_intersect` | 6 (2/2/2) | **空心厚壁圆筒** + 不等径偏心水平厚壁管正交穿孔相贯（同时形成内外两条 3D 鞍形相贯线） | 禁用实心正交双圆柱 `orthogonal_cylinder_intersect` |
| 4 | `v2_sphere_cap_cyl_keyway` | 6 (1/2/3) | 圆柱+同轴**半球冠/锥冠**回转联合体 + 偏心端面 U 型开放槽 + 贯穿键槽 | 禁用纯平面拉伸组合体 |
| 5 | `v2_saddle_trunnion_pillow` | 6 (2/2/2) | 剖分轴承座构型：底盘双耳槽 + **中心半圆轴瓦凹槽** + **斜向侧加强筋板** + 顶部油杯凸台 | 禁用直板直角肋支架 `hole_rib_bracket` / `b16` |
| 6 | `v2_wedge_arch_tunnel_block` | 6 (1/2/3) | T 型基础 + **对称双斜楔翼面** + 底部半圆拱形贯穿隧道 + 顶面沉头方腔 | 禁用单块简单倒角/燕尾块 |
| 7 | `v2_stepped_fork_lug` | 6 (2/2/2) | U 形阶梯叉架双耳环 + **同轴双耳贯穿销孔** + 颈部回转退刀环槽 | 禁用单孔凸耳 `b15` / 矩形槽块 |
| 8 | `v2_eccentric_cone_prism_join` | 6 (1/2/3) | 立式截头圆锥 + 偏心水平多边形棱柱/横圆柱正交相贯 + 贯穿通孔 | 禁用无锥体的纯柱/棱柱联合体 |
| 9 | `v2_omitted_arc_saddle_plate` | 6 (1/2/3) | **新实体：梯形双翼弧形鞍座板（带贯穿长腰孔与半圆弧槽）**；完整1视图 + 半已知视图擦除 **1–3 条可见实线/截交过渡弧段** + 缺第3视图 | 禁用钻孔方盒 `omitted_stroke_partial` / `b17` |
| 10 | `v2_omitted_oblique_manifold` | 6 (2/2/2) | **新实体：错层直角 L 型块+斜方锥台切削+相交斜贯槽与暗腔**；半已知视图**混合擦除内部虚线+台阶实线** + 缺第3视图 | 禁用盒体/直槽 `b18` / `q18` 实体 |

*(注：缺视图合计 `2+1+2+1+2+1+2+1+1+2 = 15 F`、`2+3+2+2+2+2+2+2+2+2 = 21 T`、`2+2+2+3+2+3+2+3+3+2 = 24 L`，总计 `60` 题精确闭合！)*

---

## 四、3 项强制体检门禁与去重规范（Pre-Freeze Gates）

1. **跨集与内部去重（`dedup_check.py` + `generate_blind_100_v2.py`）**：
   - 将 `Blind-18` 纳入 `HeldOutIndex`；校验 `Blind-100 v2` 与 `training/`、`data/blind_100/`、`Blind-18`、`Final-17` 之间的全图 `pHash > 6` 与 SHA-256 / 拓扑指纹 `0` 碰撞，**并新增家族构造签名（基本体组合/布尔类型/截面形态/是否有壁厚或锥面相贯）近邻核查表**直接对照 `training/synth_chinese_cad.py` 与 `Blind-18` manifests（在 `health_report.json` 输出 0 重合家族审计项）；
   - **R2 内部去重**：60 题两两扩增 `topology_fingerprint`（按 `planar/cylindrical/conical/spherical/other` 分面计数 + 归一化体积比 + BBox 比）碰撞 `= 0`；36 道清晰题全图 `pHash > 6`；同族参数向量归一化间距 `>= 0.08`；
   - **R1 内部去重**：计算剔除文字、页边距与 B 档边框后的**归一化分视图图形 ROI `pHash > 6`** + 同族参数槽间隔 + **构型签名**（分支序/已知视图/可见性切换/方法/标尺证据）碰撞 `= 0`，并在 `health_report.json` 记录每对最近邻参数距与 ROI 哈希。
2. **体检 1 — 唯一可解性实证检查（Solvability & Counterfactual Stress Gate，借鉴 `SixthView` `E7`）**：
   - 对每道 R2 题在**当前家族预设离散反事实变异集**（改变被遮挡特征的深度/位置、通孔↔盲孔反转、内/外腔壁反转、实虚腔对称镜像及缺角互补体）下生成 HLR 对比，验证在**仅保留印刷可见 2 视图像素（含补漏线擦除后）**的条件下，任意产生不同目标视图的变异体在已知印刷视图上均带来 `>= 3 px` 可分辨差异（诚实定义为**针对预设局部结构变异集的实证无歧义体检**，而非连续几何空间穷举证明）；
   - 补漏线题目擦除边总长占已知轮廓 `<= 25%` 且严禁擦除外包络闭环；R1 40 题校验几何构型唯一可解（`q05` 拒识题明确断言无标尺证据）。
3. **体检 2 — 交叉表报告与人工抽检拼图**：产出 `data/blind_100_v2/health_report.json/.md`（`家族 × 难度 × 退化档(clean/tier_a/tier_b)` 交叉表、最小全图/ROI `pHash` 距、拓扑碰撞数 `= 0`、可解性 `100/100`）及分层抽检拼图网格 `contact_sheets/*.png`。
4. **体检 3 — Oracle 100/100 闭环与 B 档反假绿门禁**：`generate_blind_100_v2.py --emit-oracle-results` 按独立世界参数构造 100 题标准结果（含 B 档精确 3×3 正逆 `homography` 与拒识题 `blocked_scale` 返回），通过 `--score-only` 运行 `scorer.py` 必达 **`100/100 pass`**；`test_scorer_anti_fake_green.py` 验证 B 档错分支、极性翻转、缺圆弧、畸变单应矩阵与拒识题捏造数值 **100% 判错**。

---

## 五、Codex CLI 串行派发拆解（严格 `<= 4` 源文件 / 次，无循环依赖）

Spec 批准后，严格按 `/codex-worker` 规范串行派发（每次 1 个内聚 Diff、完成后经 Antigravity 逐行 Diff 审查 + `pytest` 独立复验再进入下一步）：

1. **Dispatch 1（轻量路由注册表、契约与配置解耦）**：`src/gongtu_v2/eval/routes.py`（新）、`src/gongtu_v2/contracts.py`、`src/gongtu_v2/config.py`、`src/gongtu_v2/eval/summary_html.py`（迁出 `orchestrator` 循环导入，保持 `qNN` 明细入口） + `tests/unit/test_contracts_and_config.py`。
2. **Dispatch 2（Live Tier-B 矫正与逆变换编排接线）**：`src/gongtu_v2/vision/deskew.py`、`src/gongtu_v2/orchestrator.py`、`src/gongtu_v2/adapters/grading_adapter.py` + `tests/unit/test_deskew.py`、`tests/unit/test_adapters.py`。
3. **Dispatch 3（R2 沙盒阶段归因、多实体拦截与低长度极性校验）**：`src/gongtu_v2/solvers/solid/sandbox_schema.py`、`src/gongtu_v2/solvers/solid/sandbox.py`、`src/gongtu_v2/solvers/solid/worker.py`、`src/gongtu_v2/solvers/solid/line_style.py` + `tests/unit/test_sandbox_cross_platform.py`、`tests/unit/test_line_style_verifier.py`。
4. **Dispatch 4（R2 Verifier 局部精密校验与 Pipeline 补丁后验/多候选保留）**：`src/gongtu_v2/solvers/solid/verifier.py`、`src/gongtu_v2/solvers/solid/pipeline.py` + `tests/unit/test_verifier.py`、`tests/unit/test_solid_pipeline.py`。
5. **Dispatch 5（统一离线 Scorer、明细/汇总渲染同步与 `eval_blind_18` 兼容）**：`src/gongtu_v2/eval/scorer.py`、`src/gongtu_v2/eval/summary_html.py`（更新 `selected_overlay_path` 优先查找逻辑）、`scripts/eval_blind_18.py` + `tests/unit/test_scorer_anti_fake_green.py`、`tests/unit/test_eval_summary_html.py`、`tests/unit/test_blind_18.py`。
6. **Dispatch 6（去重升级、`Blind-100 v2` 生成器与 Oracle 闭环自测）**：`training/dedup_check.py`、`scripts/generate_blind_100_v2.py` + 生成 `data/blind_100_v2/`、`health_report.*`、`contact_sheets/` 与 `tests/unit/test_blind_100_v2.py`（Oracle `100/100` + 负样本反假绿）。
7. **Dispatch 7（全量验收、人工抽检拼图确认与独立 commit 冻结）**：跑通全套 `pytest`，呈交 `health_report` 与拼图网格供人工抽检确认后 commit 冻结，再正式申请批准实跑 `Blind-100 v2` 全量评测基线与 R2 Error Analysis。
