# 工图解题系统 v2（gongtu-v2）第一期 MVP 设计规格（修订定稿）

- 日期：2026-12-02
- 版本：v2.0-mvp-r1（已通过独立架构审阅并完成全部 6 项阻塞问题修订）
- 目标目录：`c:\Users\guff\Desktop\gongtu-v2`（全新独立仓库，严禁修改 `c:\Users\guff\Desktop\gongtu-agent`）
- 决策记录：[decisions-gongtu-v2.md](file:///C:/Users/guff/.gemini/antigravity/brain/8cbb8f93-8987-4311-ad70-4b7aa2447107/decisions-gongtu-v2.md)
- 只读评测基准：`c:\Users\guff\Desktop\gongtu-agent`（`app/grading/` + `data/eval/final_exam/`，18 题 / 47 计分槽 + 1 前置槽 = 48 槽全标注）

---

## 1. 目标与边界

### 1.1 第一期（MVP）交付物
1. **单题 CLI（`gongtu solve <image> --out <dir>`）**：完成质量门禁 → 视图分框与去字 → 轻量题型路由 → 对应求解管线 → 产出：
   - `lesson.html`：单文件离线交互式教学网页（同纸四视图或双/三视图、逐笔动画、右下角 WebGL 3D 视窗、STEP 附件下载）；
   - `model.step` + `model.step.validation.json`（路 2 立体题产出，经 `step_export.py` 往返体积/包围盒不变量校验）；
   - `solution.json`：统一解题结果、各视图 2D 矢量图元、`render_frames` 映射矩阵、验证指标与耗时/Token 审计日志。
2. **只读考场评测 CLI（`gongtu eval --benchmark-root <gongtu-agent-dir> --out <run-dir>`）**：批跑 18 题，将结果转为原考场 `problem_px` 像素坐标提交格式并调用只读 `score_task.py` / `score_reference_slot()`，分别输出 `47 scored`、`1 prerequisite (q08-pre-1)` 成绩、路由准确率、自纠错收敛率与耗时分位数。

### 1.2 明确不在第一期范围
- FastAPI 上传网页、登录与历史数据库（二期）；
- 真实手机拍照四点透视矫正（二期）；
- `Ortho2CAD` 本地权重部署或去尺寸微调（二期视评测结果决定）；
- 机件表达（3D 剖切 + SVG 剖面线填充）与零件图 `eDOCr2` 符号提取实现（三期，一期仅预留协议）。

---

## 2. 总体架构与目录结构

### 2.1 三路分治数据流

```mermaid
flowchart TD
    IMG[输入题图] --> PP[1. 质量门禁与去阴影<br/>preprocess.py]
    PP -->|QualityError| FAIL_Q[显式拒识: quality_rejected]
    PP --> VR[2. 视图分框 / 去字 / 轴与45°折线提取<br/>view_regions.py]
    VR --> RT[3. 轻量题型路由 & 读题抽槽<br/>快 VLM, 关长思考 <=10s]

    RT -->|route=descriptive_geometry<br/>点线面/换面/综合/命名多面体/圆锥表面| L1_A[4a. 语义锚点提取<br/>点/线/圆锥/括号隐藏/约束]
    L1_A --> L1_B[局部 OpenCV 亚像素吸附<br/>LSD + 角点 + arcs + 三等平差]
    L1_B --> L1_C[确定性数学求解 & 步骤规划<br/>point_line_plane / polyhedra / surfaces]

    RT -->|route=solid_orthographic<br/>立体截交/相贯/组合体三视图| L2_A[4b. 强 VLM 生成受限 CadQuery<br/>中度推理 <=40s]
    L2_A --> L2_B[AST 白名单 + 短命子进程沙盒<br/>父进程 JobObject 2GB + 25s]
    L2_B --> L2_C[多视图对齐 + 双向 Chamfer + 叠图<br/>推导未知视图 render_frame]
    L2_C -->|未达标且轮次<2| L2_A
    L2_C -->|达标或达上限| L2_D[原图墨迹 context 剥离<br/>STEP 往返校验 & Mesh 生成]

    RT -->|route=mechanical_part<br/>剖视/标准件/零件图| L3[三期预留协议<br/>一期返回 route_deferred]

    L1_C --> AD[5. Lesson 组装适配层<br/>timeline + 离线单文件 HTML]
    L2_D --> AD
    AD --> HTML[lesson.html + model.step]
    L1_C --> GR[6. 考场评测适配器<br/>工程坐标->problem_px + 多候选归并]
    L2_D --> GR
```

### 2.2 独立目录结构（`c:\Users\guff\Desktop\gongtu-v2`）

```text
gongtu-v2/
├── pyproject.toml                  # uv + Python 3.12（含 editable 安装与 `gongtu` CLI）
├── uv.lock / requirements-py312.lock
├── .env.example                    # 端点、快/强模型名、思考开关、超时预算
├── README.md
├── docs/
│   ├── decisions-gongtu-v2.md
│   └── specs/2026-12-02-gongtu-v2-mvp-design.md
├── src/gongtu_v2/
│   ├── cli.py                      # `gongtu solve` / `gongtu eval` / `gongtu check-env`
│   ├── config.py                   # 环境变量配置、模型档位与延时预算
│   ├── contracts.py                # 权威 SolveStatus(StrEnum) 与 Pydantic 数据契约
│   ├── utils/
│   │   └── coords.py               # 唯一真相源第一角世界坐标系 ↔ 2D视图 ↔ 原图像素
│   ├── llm/
│   │   ├── client.py               # OpenAI 兼容多模态客户端（超时、重试、耗时/Token 埋点）
│   │   └── prompts/                # 路由、路1锚点、路2初稿、路2叠图纠错 prompt
│   ├── vision/
│   │   ├── preprocess.py           # 质量门禁 + 去阴影（迁移自原 preprocess.py）
│   │   ├── view_regions.py         # 视图分框/去字/OX/OZ/45°折线提取（含 q08/q15/q16 逻辑）
│   │   ├── arcs.py                 # 圆/圆弧/椭圆检测（迁移自原 arcs.py）
│   │   └── anchor_snap.py          # 路 1 专用：局部窗口 LSD/角点/圆弧吸附 + 三等平差
│   ├── router/
│   │   └── classifier.py           # 轻量题型路由 + 目标视图/填空/方法/部分已知标识提取
│   ├── solvers/
│   │   ├── descriptive/            # 路 1：迁移 point_line_plane/linear/planar/constructions/
│   │   │                           #       methods/planner + polyhedra 分类 + surfaces 圆锥
│   │   ├── solid/
│   │   │   ├── ast_guard.py        # CadQuery AST 静态白名单守卫
│   │   │   ├── hlr.py              # 统一第一角世界坐标 OCCT HLR（保留解析圆/椭圆）
│   │   │   ├── worker.py           # 隔离子进程执行器（stdout 重定向 + HLR + STEP + Mesh）
│   │   │   ├── sandbox.py          # 父进程控制器（JobObject 2GB/单进程 + 最小隔离 env）
│   │   │   ├── verifier.py         # 已知视图对齐、未知视图 frame 推导、Chamfer、叠图与 context 剥离
│   │   │   └── pipeline.py         # 路 2 闭环控制器（初稿 → 沙盒 → 校验 → ≤2 轮纠错）
│   │   └── mechanical/
│   │       └── protocols.py        # 路 3 预留协议（AnnotationExtractor / SectionSolver）
│   ├── viewer/                     # Vendored 自 C:\Users\guff\.workbuddy\skills\mechanical-drawing-tutor
│   │   ├── VENDOR_NOTICE.md        # 记录源路径、拷贝日期、许可与坐标系一致性核验记录
│   │   ├── interactive_lesson.py
│   │   ├── render_scene.py
│   │   ├── four_view_sheet.py
│   │   ├── cad_projection.py
│   │   ├── step_export.py
│   │   ├── mesh_export.py
│   │   ├── font_support.py
│   │   ├── assets/interactive-lesson.html
│   │   └── assets/cad-viewer.js
│   └── adapters/
│       ├── lesson_builder.py       # 路 1/路 2 结果 → Version 1 lesson JSON（含 timeline）
│       └── grading_adapter.py      # 工程坐标→problem_px 变换 + 多候选归并 + 只读评分调用
└── tests/
    ├── unit/                       # 坐标系、AST 安全、沙盒冷启动、Chamfer、锚点吸附、lesson 校验
    └── integration/                # 真图端到端回归 + 只读考场冒烟测试
```

---

## 3. 统一坐标系与核心数据契约

### 3.1 唯一真相源：国标第一角右手世界坐标系（已修正 `top` 极性与 HLR 视向）
全部三维模型、HLR 投影与前端四视图严格遵循同一右手系（与 `viewer/cad_projection.py` 逐符号一致；单位 `mm`，无尺寸题以标称 `mm` 并标 `source_mode="proportional"`）：
- **世界轴**：`+X` 向右（宽）、`+Y` 向后/进纸面（深）、`+Z` 向上（高）。
- **三视图 2D 工程坐标 `(u, v)` 统一约定 `+u` 向右、`+v` 向上**，对应 OCCT `gp_Ax2(O, N, Vx)`（右手系 `Vy = N × Vx`）：
  - **`front`（主视，左上）**：`N=(0, -1, 0), Vx=(1, 0, 0) => Vy=(0, 0, 1)` → **`u = +x, v = +z`**；观察深度近者为 `-y`。
  - **`top`（俯视，左下）**：`N=(0, 0, 1), Vx=(1, 0, 0) => Vy=(0, 1, 0)` → **`u = +x, v = +y`**（后侧朝上、前侧朝下，严格符合第一角展开）；观察深度近者为 `+z`。
  - **`left`（左视，右上）**：`N=(-1, 0, 0), Vx=(0, -1, 0) => Vy=(0, 0, 1)` → **`u = -y, v = +z`**（前侧朝右、后侧朝左，严格符合第一角展开）；观察深度近者为 `-x`。
  - **`iso`（轴测，右下）**：`N=(1, -1, 1), Vx=(1, 1, 0)`。
- **工程坐标到原题图像素坐标统一映射（`utils/coords.py`）**：
  - 三个视图一律采用统一正向/向上约定：`px = ox + sx * u, py = oy - sy * v`（`sx > 0, sy > 0`，即 `frame_to_matrix` 的 `scale_x = +sx > 0, scale_y = -sy < 0`），彻底杜绝原仓对 `top` 偷偷反转 `scale_y` 的隐患。
- **路 1 桥接原画法几何库边界**：原仓 `point_line_plane.py` 等约定 `y_legacy` 指向观察者（前），在 `solvers/descriptive/` 唯一适配边界执行 `y_legacy = -y_world` 且 `v_top_legacy = -v_top_v2`，由 M0 非对称三棱锥单测锁定三视图方位与可见性。

### 3.2 权威状态码与核心数据契约（`contracts.py`）
冻结单一权威枚举 `SolveStatus(StrEnum)`，全系统与状态矩阵严格一一对应：
- `solved` | `candidate_consistent` | `ambiguous` | `partial`
- `quality_rejected` | `route_deferred` | `calibration_conflict` | `blocked_scale` | `underdetermined` | `no_solution` | `invalid_input`
- `sandbox_rejected` | `kernel_timeout` | `kernel_failed` | `verification_failed` | `export_failed`

核心模型对象：
1. `ProblemViewLayout`：`view_regions[]`、`layout_evidence`（含 `horizontal_guides_y`, `vertical_guides_x`, `miter_lines_45[]`, `text_boxes[]`）、`split_evidence`，以及内存态去文字前景掩码 `clean_binary_mask` 与各已知视图带边距裁剪图。
2. `RouteDecision`：`route`（`descriptive_geometry | solid_orthographic | mechanical_part | unsupported`）、`confidence`、`given_views`、`target_views`、`partial_known_views`（如 `q18` 主视图已知不完整）、`subtask_specs`（子题类型、命名对象、填空槽、指定方法 `comprehensive`/`change_of_planes`、是否保留痕迹）。
3. `SolveResult`：`status: SolveStatus`、`route`、`candidates[]`（支持多解/多方法独立表达；每个 candidate 含 `projections{view -> {points, lines, curves}}`、`object_projections{obj_id -> ...}`、`render_frames{view -> 2x3 matrix}`、`text_answers{slot -> list[str]}`、`steps[]`、`traces[]`）、`validation`（残差、Chamfer、各向异性拉伸比、B-Rep 统计、耗时与 Token）、`artifacts`（`step_path`, `step_validation_path`, `lesson_html_path`, `debug_overlays[]`）。

---

## 4. 核心管线详细设计

### 4.1 预处理门禁、视图切分与轻量路由
1. **`vision/preprocess.py`**：沿用原质量门禁（`MIN_SIDE=320`, `MIN_STD=18`, `MIN_INK=0.002`, `MAX_INK=0.60`, `MAX_SIDE=2000`）+ 去阴影，`ENABLE_DESKEW=0`。
2. **`vision/view_regions.py`**：完整继承原仓已达标核心启发式——包括 `split_region`（`q08` 上下误并分裂）、`recover_dashed_corners`（`q15` 断续笔迹恢复）与 `crossings`（`q16` 十字中心轴待补区识别）；新增显式输出 `clean_binary_mask`、`text_boxes[]` 以及 `OX`/`OZ`/45° 折线参数（斜率 `m` 与交点 `(x_oz, y_ox)`，供后续未知视图 `render_frame` 推导）。
3. **`router/classifier.py`**：调用**快视觉模型（关长思考，单次 ≤10s）**，输入「原图 + 视图框编号缩略图」，输出严格 JSON `RouteDecision`，并对 `view_regions` 中偶发的 `unknown` 视图结合题干语义消歧。

### 4.2 路 1：画法几何 + 命名多面体/解析曲面管线
覆盖考场 **9 题**：`q01`（三棱锥+5填空）、`q04`（圆锥表面点/折线 8 槽）、`q05`（点到面距离 15mm）、`q06`（过点交两线）、`q07`（两有界平面交线）、`q10`（共面补全）、`q11`（面内等边三角形）、`q12`（等长相交线）、`q13`（水平面与正垂面交线/可见性/步骤）：
1. **语义锚点提取**：快视觉模型在叠加外侧刻度带的已知视图上，识别运算族与命名对象（顶点名 `S/A/B/C/K`、括号隐藏标注如 `(b)`、圆锥母线/底圆参数、直线/平面约束、物理距离值与单位），输出每个锚点在对应视图的粗像素坐标。
2. **局部 OpenCV 亚像素吸附（`vision/anchor_snap.py`）**：
   - 在 `clean_binary_mask` 上以粗锚点为中心截取局部窗口（`r = max(18px, 0.03 * min(W, H))`，排除 `text_boxes`），调用 `cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)` 提取局部线段并求端点/交点，对孤立点取连通域质心，对圆锥底圆等曲边按需调用 `arcs.py`；
   - 将锚点吸附至最近合法几何特征并记录 `snap_delta_px`；窗口内无有效特征则显式标 `unconfirmed`，不编造坐标；
   - 执行三等投影轴联合平差（`front/top` 共 `x`、`front/left` 共 `z`、`top/left` 共 `y`；`OX`/`OZ` 直接吸附至 `view_regions` 检出导引线），残差超限返回 `calibration_conflict`。
3. **确定性数学求解与步骤规划（`solvers/descriptive/`）**：
   - 复用原仓纯 NumPy 求解器：`point_line_plane.py`、`linear_geometry.py`、`planar_geometry.py`、`constructions.py`、`construction_methods.py`、`construction_planner.py`，**并明确迁入 `polyhedra.py`（命名多面体投影 + `classify_plane`/`classify_line` 支撑 `q01` 5 项填空）与 `surfaces.py` 圆锥解析求解（支撑 `q04` 6 点 + 2 折线及括号隐藏标志）**。
   - 保留多视图可见性与转折点输出（支撑 `q13-4`），以及带 `depends_on` DAG、`evidence_ref`、数值残差检查和规范操作名的分步计划（支撑 `q13-5` 与前端逐笔动画）。
   - 无标尺遇毫米物理距离（如 `q05` 的 `15mm`）严禁按 DPI 猜测，显式返回 `blocked_scale` 并保留符号方程与教学步骤。

### 4.3 路 2：立体截交/相贯 + 组合体三视图管线
覆盖考场 **9 题**：`q02, q03, q08, q09, q14, q15, q16, q17, q18` 及同类立体题：
1. **受限 `CadQuery` 初稿生成**：
   - 调用**强多模态模型（中度推理预算，单次 ≤40s）**，输入「原题整图 + 各已知视图高清裁剪图 + 视图宽高像素比 + 第一角世界坐标系规范」。
   - 模型输出 JSON：`cadquery_code`, `source_mode`（`dimensioned` / `proportional`）, `assumptions[]`, `symmetry_axis_hint`（若为水平轴回转体如 `q14`，要求将回转中心轴置于 `y = 0`）。
   - 约定必须实现 `def build_model() -> cq.Workplane | cq.Shape:`。
2. **双层硬隔离代码沙盒（`ast_guard.py` + `sandbox.py` + `worker.py`）**：
   - **静态 AST 守卫**：
     - 允许 `import cadquery [as cq]`、`import math`、`from math import ...`；允许辅助函数、列表推导式、循环占位符 `_` 及安全内置（`range, len, min, max, abs, round, sum, enumerate, zip, float, int, tuple, list, bool, sorted, reversed`）；
     - 禁止任何其他模块导入；禁止任何以 `_` 开头的 `ast.Attribute` 访问（封堵 `__class__`/`__subclasses__`/`.wrapped` 逃逸）；禁止调用 `open, eval, exec, compile, __import__, getattr, setattr, delattr, globals, locals, vars, input, breakpoint`；限制源码 ≤ 32 KB、AST 节点 ≤ 2500。
   - **父进程隔离控制 + 短命子进程（经 Windows 实测修正）**：
     - 启动命令：`[sys.executable, "-I", "-B", "-m", "gongtu_v2.solvers.solid.worker"]`（依赖 M0 将 `gongtu_v2` 以 editable 安装进 `.venv`），工作目录为本次独占临时目录 `tmp_dir`；
     - **最小白名单环境变量**（经实测解决 `ezdxf` 家目录崩溃）：仅传 `{"SYSTEMROOT": os.environ["SYSTEMROOT"], "TEMP": tmp_dir, "TMP": tmp_dir, "USERPROFILE": tmp_dir, "XDG_CONFIG_HOME": tmp_dir}`，绝不透传 `PATH`、用户真实家目录或任何 API 密钥；
     - **父进程挂载 Windows `JobObject`**：同时启用 `JOB_OBJECT_LIMIT_PROCESS_MEMORY (2GB)`、`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000)` 与 `JOB_OBJECT_LIMIT_ACTIVE_PROCESS (0x0008, limit=1)`（禁派生子进程 + 超时强杀自动清树），硬超时 `25s`；
     - **Worker 内部**：执行 `build_model()` 前将 `sys.stdout` 重定向至 `io.StringIO`（防 `print()` 污染协议），随后在同进程完成 B-Rep 合法性校验 → 统一第一角 HLR 投影（保留解析圆/椭圆）→ `step_export.export_step()` 往返校验 → `mesh_export.mesh_from_shape()`，最后向真实 `stdout` 写入单条受限大小 JSON（≤ 24 MB）。
3. **已知视图对齐 + 未知目标视图 `render_frame` 推导 + 双向 Chamfer 校验 + 上下文墨迹剥离（`verifier.py`）**：
   - **已知视图对齐（兼容真实扫描各向异性）**：
     - 优先在多已知视图共享轴约束下拟合等比相似变换 `Sim(2)`（`front/top` 共 `sx, ox`，`front/left` 共 `sy, oy`）；
     - 针对真实试卷截图存在 8%~18% 横纵扫描拉伸（如 `q01/q10/q14/q17`），若允许独立 `(sx, sy)` 显著降低 Chamfer 残差且 `max(sx/sy, sy/sx) <= 1.20`，则放行并记录审计字段 `anisotropic_scan_ratio`（并按三等关系传递各向异性比例）。
   - **未知目标视图 `render_frame` 确定性推导（4 分支闭环）**：
     - 分支 A（缺主视如 `q16`）：`ox, sx` 继承 `top`，`oy, sy` 继承 `left`（唯一确定；主视十字中心轴仅作交叉验证，不入 Chamfer 墨迹）；
     - 分支 B（原图印有 `OX`/`OZ`/45° 折线如 `q17/q18`）：用实测 `y_ox, x_oz` 与折线斜率 `m` 精确计算未知视图绝对位置（`px_left = x_oz + (py_top - y_ox)/m` 或 `py_top = y_ox + m*(px_left - x_oz)`）；
     - 分支 C（缺左且无竖轴如 `q02`）：`oy, sy` 继承 `front`，`sx` 继承 `|sy_top|`，水平置于主视右侧空白区；
     - 分支 D（缺俯且无横轴如 `q14`）：`ox, sx` 继承 `front`，`sy` 继承 `|sx_left|`，并将工程坐标纵原点归零至回转中心轴（满足考场 `v_eng=0` 对齐约定）。
   - **双向像素距离场（Symmetric Chamfer）**：
     - 在干净去字二值图 $I_{\text{obs}}$ 与等线宽 HLR 渲染图 $I_{\text{proj}}$ 上计算双向 `cv2.distanceTransform`：
       - 召回侧 $d_{\text{obs}\to\text{proj}}$ 与精确侧 $d_{\text{proj}\to\text{obs}}$ 的 P90 及容差覆盖率（$\tau = \max(3\text{px}, 0.015 \cdot \min(w_{\text{view}}, h_{\text{view}}))$）；
       - 对 `partial_known_views`（如 `q18` 缺漏线主视图），仅强约束召回侧（已有笔迹须被解释），不惩罚合理新增漏线；
       - 通过门槛：完整已知视图双侧覆盖率 $\ge 0.85$ 且双侧 P90 $\le \tau$；各向异性比 $\le 1.20$。
   - **红蓝叠图与最多 2 轮闭环自纠错**：
     - 未达标或沙盒报错时，将「已知视图原图 + 蓝(原图)/红(HLR 实虚线)叠图 + 数值残差/报错摘要 + 上版代码」反馈强模型修正，**最多 2 轮**，达标即早停；全部未达标时保留最优合法 B-Rep 并标为 `partial` 或 `verification_failed`。
   - **原图墨迹上下文剥离（防 `extra marks` 误杀）**：
     - 对 `ink_status` 为 `partial`/`present` 的目标视图（如 `q03-2, q09-2, q18-1, q08-1, q15-1`），用原图距离变换检测每条 HLR 边/曲线采样点：若 $\ge 90\%$ 采样点落在原图已有墨迹 $\le \tau_{\text{ctx}}$（默认 `5.5px`）内，自动标记 `role="context"`，其余新增答案边保持 `role="answer"`。

### 4.4 路 3：远期预留协议（`solvers/mechanical/protocols.py`）
一期仅定义 `Protocol` 接口与占位类型，不安装 `eDOCr2` 或剖切重依赖：
- `AnnotationExtractor`：未来对接 `eDOCr2` 提取标题栏、尺寸、GD&T 框格与标准件代号。
- `SectionSolver`：未来对接 OCCT 剖切与 45° SVG 剖面线填充。

---

## 5. 离线交互前端与只读考场适配

### 5.1 单文件离线交互式 HTML 组装（`adapters/lesson_builder.py`）
- 前端源码 vendored 自 `C:\Users\guff\.workbuddy\skills\mechanical-drawing-tutor`（在 `viewer/VENDOR_NOTICE.md` 记录来源、时间与坐标系核验结果），全程零外链 CSP，双击即可离线打开。
- **路 2**：调用 `four_view_sheet.compose_four_views()` 排布同纸四视图（`front/top/left/iso`），已知视图置入 `layer="given", stage=0`，待求视图与新增漏线拆分为分步 `timeline.actions`（外轮廓 → 截切/槽孔可见边 → 内部隐藏虚线），右下角挂载经 `step_export.py` 往返校验通过的 `model3d` 与 base64 `.step` 下载按钮。
- **路 1**：按需排布两/三视图（无 `model3d` 时前端自动隐藏 3D 视窗），将 `construction_planner` 各步（投影辅助线、换面新轴、实长圆弧、交点、答案线）映射为 `construction`/`transfer`/`solution` 图层与逐笔 `timeline.actions`；多方法题（如 `q05/q11` 的综合法与换面法）各生成独立 HTML。

### 5.2 只读考场评测适配器（`adapters/grading_adapter.py`）
严格对齐原仓库 `scripts/score_full_exam.py` 与 `app/grading/score_task.py` 真实契约（不修改原仓库任何文件）：
1. **坐标变换**：在提交前显式使用每视图 `render_frames` 将工程坐标 `points/lines/curves` 变换至原题图像素坐标 `problem_px`，同时在子项级写入 `answer["render_frame"]`（供 `q14-1` 等特殊注册模式使用；可见性子项写入 `projections[view]["render_frame"]`）。
2. **多候选归并**：对含多解/多分支（如 `q11`, `q18-2`）的题，逐 candidate 调用 `score_reference_slot()` 后按原仓口径归并（全一致取同态，分歧标 `ambiguous`）。
3. **47 + 1 双口径与已知题面瑕疵标注**：分别汇报 `47 scored` 计分项、`1 prerequisite (q08-pre-1)` 视图分离项，并在报告中单列已知题面限制（`q05` 无物理标尺冻结为 `pending`/`blocked_scale`、`q03` 原图左斜边印刷瑕疵备注），防止混淆算法退化与数据本身限制。

---

## 6. 错误处理与权威状态码矩阵

| 阶段 | 触发条件 | `SolveStatus` | 处理行为 |
| --- | --- | --- | --- |
| 质量门禁 | 过小/空白/过曝/过暗 | `quality_rejected` | 立即终止并输出中文重拍指引 |
| 题型路由 | 剖视/断面/标准件/零件图 | `route_deferred` | 返回三期未开放提示，不强行路由 |
| 路 1 吸附/平差 | 局部无几何特征或三等残差超限 | `calibration_conflict` | 保留局部诊断图，拒绝输出错解 |
| 路 1 求解 | 无标尺求毫米距离（如 q05） | `blocked_scale` | 输出符号方程与教学步骤，标缺尺度 |
| 路 1 求解 | 欠约束 / 无几何解 / 多对称分支 | `underdetermined` / `no_solution` / `ambiguous` | 显式保留原因或全部有效分支 |
| 路 2 静态检查 | AST 违规或语法错误 | `sandbox_rejected` | 反馈具体违规行触发重写（计入 2 轮上限） |
| 路 2 沙盒运行 | 超过 25s 硬超时 | `kernel_timeout` | JobObject 回收进程树，反馈超时诊断 |
| 路 2 沙盒运行 | 2GB OOM / 崩核 / 非法 B-Rep / 空 HLR | `kernel_failed` | 反馈错误栈触发重写或终止 |
| 路 2 闭环校验 | 2 轮纠错后 Chamfer 仍未达标 | `verification_failed` / `partial` | 输出最优候选与红蓝叠图诊断，不冒充成功 |
| 产物导出 | STEP 往返误差超限 / lesson 校验失败 | `export_failed` | 阻断污染产物发布，保留原始 JSON |

---

## 7. 测试与验证策略

1. **纯本地单元测试（零 API 消耗，`pytest tests/unit`）**：
   - `test_coords.py`：非对称三棱锥（类 `q01`）验证第一角世界坐标与主/俯/左三视图投影、深度遮挡、以及与原画法几何库 `y_legacy = -y_world` 双向转换无翻转。
   - `test_ast_guard.py`：验证常见 CadQuery 写法（含 `from math import ...`、`for _ in range(...)`、辅助函数、列表推导）全部放行，且 15+ 越权/逃逸 payload 全部拦截。
   - `test_sandbox_worker.py`：以 `-I -B -m gongtu_v2.solvers.solid.worker` + 最小白名单 env + 父进程 JobObject 真实冷启动，验证阶梯块/带孔圆柱/斜截柱的 HLR、STEP 往返校验、Mesh、stdout 污染免疫、子进程派生拦截与超时强杀。
   - `test_verifier.py`：验证对称 Chamfer、20% 内各向异性扫描对齐、4 分支未知视图 `render_frame` 推导、补漏线单侧约束与 `role="context"` 墨迹剥离。
   - `test_anchor_snap.py`：验证含干扰文字图上的局部 LSD/角点吸附误差 ≤ `1.5px` 与三等平差。
   - `test_lesson_builder.py` & `test_grading_adapter.py`：验证路 1/路 2 产出 100% 通过 `interactive_lesson.validate_lesson()`，以及像素变换与多候选归并满足 `score_task.py` 契约。
2. **真题分阶段回归**：M1–M6 每完成一个模块即用对应真题样例验收，M6 收口跑通全部 18 题 / 48 槽只读考场并人工抽查离线 HTML 与 WebGL 3D/STEP 交互效果。

---

## 8. Codex（`sol`）分模块实施拆解（获批后执行）

获批后将按 `codex-worker` 流程拆分为 7 个可独立验收的里程碑（每步验收通过后再进下一步）：
- **M0 骨架、统一环境与坐标系硬门禁**：建 `c:\Users\guff\Desktop\gongtu-v2`、`uv` Python 3.12 环境（editable 安装）、vendored 迁入 `viewer/`（附 `VENDOR_NOTICE.md`）、落盘 `docs/`、`contracts.py`、`utils/coords.py` + 非对称三棱锥坐标系单测通过。
- **M1 视觉门禁、视图切分与局部锚点吸附**：迁移 `preprocess.py`/`view_regions.py`（保留 `q08/q15/q16` 逻辑并暴露去字掩码与 `OX`/`OZ`/45° 折线）/`arcs.py`，实现支持命名点/括号隐藏/圆锥的 `anchor_snap.py` + 视图定位不退化验收。
- **M2 CadQuery 双层沙盒与统一 HLR/STEP/Mesh**：实现 `ast_guard.py`、`hlr.py`、`worker.py`、`sandbox.py` + Windows `-I` 最小 env 冷启动与逃逸/超时单测验收。
- **M3 视图对齐、未知视图推导、Chamfer 校验与 Context 剥离**：实现 `verifier.py` + 4 分支 `render_frame` 推导与各向异性/叠图单测验收。
- **M4 LLM 快慢路由与路 2 立体闭环**：实现 `llm/`、`router/classifier.py`、`solvers/solid/pipeline.py` + 在典型立体题（`q02, q03, q14, q16, q18`）实测闭环准确率与单题耗时（≤90~120s）。
- **M5 路 1 画法几何/多面体/圆锥迁移与衔接**：迁移原仓确定性求解与规划模块（含 `polyhedra.py` 与 `surfaces.py` 圆锥），衔接 VLM 锚点 + `anchor_snap.py` + 在典型题（`q01, q04, q05, q06, q07, q11, q12, q13`）实测。
- **M6 离线交互 HTML 组装、CLI 与 18 题只读考场收口**：实现 `lesson_builder.py`、`grading_adapter.py`、`cli.py`，跑通 18 题 / 48 槽只读考场（`47 scored + 1 prerequisite`）并交付验收报告。
