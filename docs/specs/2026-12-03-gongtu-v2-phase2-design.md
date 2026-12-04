# 工图解题系统 v2（gongtu-v2）二期技术方案与实施规格（修订定稿）

- 日期：2026-12-03
- 版本：v2.1-phase2-r2（已通过独立架构审阅 B1–B7 及仿人改进代码验证；合入轻量拓扑约束、门控线面先验、形体分析 CoT、增量物理锁定，并按「先纯本地零魔搭任务、后魔搭算力任务」重排实施顺序）
- 目标仓库：`c:\Users\guff\Desktop\gongtu-v2`（只读引用 `c:\Users\guff\Desktop\gongtu-agent`，严禁修改原仓库）
- 决策记录：[decisions-gongtu-v2-phase2.md](file:///C:/Users/guff/Desktop/gongtu-v2/docs/decisions-gongtu-v2-phase2.md)
- 基线参考：`outputs/phase1_grad_final17/eval_report.json`、`outputs/phase1_grad_blind18/eval_report.json`

---

## 1. 背景、一期失败归因与二期目标

### 1.1 一期真实基线与定量失败归因

基于一期结项实测产物（使用 `qwen3-vl-flash` + `qwen3-vl-plus`），全自动端到端基线如下：

| 评测集 | 样本规模 | 通过情况 | 均分 / 路由准确率 | 暴露的核心结构性瓶颈 |
| --- | --- | --- | --- | --- |
| 原考场真实扫描（`final17`） | 17 题（16 道可解题 + `q05` 无标尺冻结）/ 45 有效计分槽 | **2 pass** / 18 wrong / 21 unanswered / 2 ambiguous（仅 `q10`, `q16` 全过） | 槽位通过率 4.4%（可解题 2/16 = 12.5%） | 扫描歪斜/噪声下锚点大漂移、VLM 3D 拓扑与比例失真、实虚线盲区 |
| 盲测基准（`blind18`） | 18 题（Route 1×9 + Route 2×9，程序渲染第一角法） | **4 / 18 pass**（22.2%：Route 1 过 `b02,b03`；Route 2 过 `b10,b15`） | 均分 `0.434`，路由 `17/18` | 即使无扫描噪声，VLM 自由回归坐标与无尺寸 3D 推理仍存在系统性短板 |

逐路失败归因矩阵：

| 路线 | 失败类型 | 典型样本与真实日志证据 | 根因定位 |
| --- | --- | --- | --- |
| **Route 1** | 粗锚点大漂移 / 未确认 | `q13`（`C (x) differs by 152.44 px`）、`b01`（`O_axis`）、`b08`（`BC_top`）、`b09`（`O_front/M_front/O_top`） | VLM 自由回归像素坐标误差常超局部吸附半径 `max(18px, 0.03*min(W,H))` |
| **Route 1** | 单点贪心误吸 / 可见性判反 | `q01`、`q06`、`q07`（`type_errors: ac_hidden_front`）、`b04`（0.73，多出 1 点）、`b05`（`no_solution`） | 独立局部吸附未利用跨视图“长对正/高平齐/宽相等”联合约束；可见性深度判定缺陷 |
| **Route 1** | Schema 缺字段 / 下游求解器崩溃 | `q04`（`invalid_input: 0`）、`b06`（`KeyError: 'C'`）、`b07`（`float(None)`）、`q01-2..6`（填空全 `unanswered`） | 提取 JSON 缺省键未校验容错；`b07` 正向距离求解与 `q01` 填空槽位回填缺失 |
| **Route 2** | **Verifier 实虚线极性盲区** | `q02`（已知视图 `recall 99.6% / prec 100%` 判 `candidate_consistent`，左视图却漏 7 边）、`b13`（已知视图 `100%/100%`，俯视图仅 `0.41`） | `verifier.py` `_ChamferCrop.rasterize()` 将可见实线与隐藏虚线混画为同一二值掩码，导致前后/内外翻转“假通过” |
| **Route 2** | 无尺寸 3D 拓扑与比例发散 | `q03/q08/q09/q14/q17`、`b11/b12/b14/b16/b17`（2 轮纠错后仍 `partial`，P90 达 5–48px） | 通用 VLM 未针对“第一角法 + 无尺寸 + 缺一视图 + 截切/相贯”专项训练，初稿偏差过大导致 2 轮叠图拉不回 |
| **Route 2** | 缺线视图路由退化 | `b18`（`got=unsupported`，`Layout fallback: insufficient evidence`） | VLM 返回非法 JSON/超时后落入 `classifier.py` 启发式 fallback，而全图均有墨迹的补漏线题不满足 `len(given_views)>=2 and target_views` |

### 1.2 二期北极星指标与硬约束

1. **准确率目标（全自动、零人工干预）**：
   - 分层盲测集 **Blind-100**：总通过率 **$\ge 75\%$**（其中 Route 1 $\ge 80\%$，Route 2 $\ge 70\%$；30% 扫描退化子集通过率 $\ge 65\%$）；
   - 原考场真实扫描 **Final-17**（作为 OOD 真实考场基准）：**16 道可解题通过 $\ge 9$ 题（$\ge 56.3\%$）**，且 `q05`（无标尺）继续保持诚实拒识 `blocked_scale`（`pending`）；
2. **耗时与成本目标**：
   - 自托管微调 `Qwen3-VL-8B` 单题平均端到端耗时 **$\le 45\text{s}$**（P90 $\le 75\text{s}$），边际 API 费用 **$\approx \$0$**（魔搭按需启动）；
3. **可复现与学术严谨性目标**：
   - 统一 `--score-only` 离线重算（进程级禁止导入 `gongtu_v2.llm`）+ 裁判正反自检 CI 100% 通过 + Blind-100 与训练集 0 泄漏；
   - 输出 5 档完整消融对照表（分 Route 1 / Route 2 并隔离 SFT 与 Best-of-N 收益）。
4. **硬边界（延续一期）**：
   - 严禁修改 `c:\Users\guff\Desktop\gongtu-agent`；
   - 全局唯一国标第一角右手坐标系（`utils/coords.py`：`+X` 右、`+Y` 后进纸面、`+Z` 上；`front=(x,z)`, `top=(x,y)`, `left=(-y,z)`）不可破坏；
   - 不开发 Web 服务、不做大角度手机四点透视矫正、不实现 Route 3（剖视/零件图）。

---

## 2. 总体架构演进与仓库目录规划

### 2.1 二期端到端架构（2A / 2B / 2C 协同）

```mermaid
flowchart TD
    IMG[输入题图] --> PP[1. 质量门禁 + 去阴影<br/>preprocess.py 禁用旧 enable_deskew]
    PP --> DS[1.5 OX/OZ 轻量仿射旋正 0.3°~5°<br/>vision/deskew.py<br/>记录 M_deskew 与 M_inv]
    DS --> VR[2. 视图分框 / 去字 / 轴与45°折线<br/>view_regions.py 支持灰度数组输入]
    VR --> RT[3. 路由与槽位解析<br/>VLM 1次重试 + 放宽补漏线 fallback 修复 b18]

    RT -->|Route 1 画法几何| R1_SOM[4a. CV 候选点 + 轻量邻接/共线拓扑图<br/>渲染纯数字 Set-of-Mark 标号图 01..40]
    R1_SOM --> R1_VLM[4b. 快 VLM 标号选择题<br/>Top-3 标号 + 拓扑骨架 + 线面类型先验]
    R1_VLM --> R1_ADJ[4c. 环路重排 + 拓扑/门控先验联合平差<br/>+ 常坐标/共面合并一次性归零]
    R1_ADJ --> R1_SOL[4d. 加固版确定性求解器<br/>修复 q01/q04/q07/q12/b04..b09]

    RT -->|Route 2 立体三视图| R2_GEN[5a. Qwen3-VL-8B SFT/GRPO 或云端强模型<br/>Best-of-N + 可选青色补漏线图 + 两段物理锁定]
    R2_GEN --> R2_SBX[5b. 跨平台 AST+沙盒 Win JobObject / Linux rlimit<br/>支持 build_base_envelope + apply_features]
    R2_SBX --> R2_VER[5c. 极性分离 + outer_aligned 外环校验<br/>三色叠图 + 始终基于 best 基底防劣化覆盖]
    R2_VER -->|未达标且轮次<2| R2_GEN
    R2_VER -->|达标或达上限| R2_OUT[5d. 旋正空间完成 context 墨迹剥离]

    R1_SOL --> INV[6. 落盘前将 RenderFrame 左乘 M_inv<br/>写入 solution.json mode=deskew_affine]
    R2_OUT --> INV
    INV --> EV[7. 统一离线 Scorer & 5档消融报告<br/>cli --score-only 直调 eval/scorer.py 零 llm 导入]
```

### 2.2 新增与改造模块清单

```text
gongtu-v2/
├── docs/
│   ├── decisions-gongtu-v2-phase2.md             # 二期架构决策记录
│   └── specs/2026-12-03-gongtu-v2-phase2-design.md
├── src/gongtu_v2/
│   ├── config.py                                 # [改造 2A] 增快/强双端点覆盖、Best-of-N、temperature、thinking=off
│   ├── llm/client.py                             # [改造 2A] 支持 tier 独立端点、temperature、vLLM HTTP 400/422 回退
│   ├── vision/
│   │   ├── deskew.py                             # [新增 2A] 基于 OX/OZ 的轻量仿射旋正与 M_inv 矩阵合成
│   │   ├── view_regions.py                       # [改造 2A] recognize_views 支持灰度数组输入
│   │   ├── som_candidates.py                     # [新增 2A] 全图几何特征+轻量邻接/共线拓扑图+纯数字 SoM
│   │   ├── joint_adjust.py                       # [新增 2A] Top-K 离散优化+拓扑/门控先验平差+合并归零
│   │   └── guide_overlay.py                      # [新增 2A] 可选只读青色跨视图对齐/黄色补漏线警示辅助图
│   ├── solvers/
│   │   ├── descriptive/                          # [改造 2A] 接入 SoM+拓扑平差，修复 q01/q04/q07/q12/b04..b09
│   │   └── solid/
│   │       ├── ast_guard.py                      # [改造 2A] 放行 build_base_envelope/apply_features 辅助函数
│   │       ├── sandbox_schema.py                 # [新增 2A] 平台无关沙盒契约（解除 worker.py 对 Win32 强依赖）
│   │       ├── sandbox.py                        # [改造 2A] Win32 JobObject + Linux POSIX rlimit/killpg 双后端
│   │       ├── line_style.py                     # [新增 2A] 沿 HLR 边连续墨迹占比与游程实虚线极性检测
│   │       ├── verifier.py                       # [改造 2A] 三态线型、极性校验、outer_aligned 外环对齐、三色叠图
│   │       └── pipeline.py                       # [改造 2A] Best-of-N + best 基底回退 + 两段物理锁定 patch_mode
│   ├── router/
│   │   └── classifier.py                         # [改造 2A] VLM JSON 失败 1 次重试 + 补漏线 fallback 修复 b18
│   ├── cli.py                                    # [改造 2A] --score-only 直调 eval/scorer.py，严禁导入 orchestrator
│   └── eval/
│       ├── runner.py                             # [新增 2A] 统一推理执行器（写 run_manifest + telemetry）
│       ├── scorer.py                             # [新增 2A] 纯离线评分器（--score-only，禁止导入 llm，统一 overlay_scored.png）
│       └── ablation.py                           # [新增 2A] 5 档消融汇总（分 Route1/Route2、隔离 SFT 与 Best-of-N）
├── scripts/
│   ├── generate_blind_100.py                     # [新增 2A] 分层 Blind-100 盲测集生成器（含 30% 扫描退化）
│   └── run_ablation.py                           # [新增 2A] 一键跑批与离线重算入口
├── training/                                     # [新增 2B/2C] 独立于推理包，供魔搭 CPU/GPU 实例运行
│   ├── check_rocm_env.py                         # 5 分钟 MI300X ROCm/vLLM/ms-swift 上机预检脚本
│   ├── synth_chinese_cad.py                      # 参数化中国工图 8 大家族生成器（10k-12k，可扩至 15k）
│   ├── convert_ortho2cad.py                      # Ortho2CAD/DeepCAD 代码转译与去尺寸第一角重渲染（5k-8k）
│   ├── build_refinement_pairs.py                 # 调用线上 verifier+prompt 构造同分布三色叠图自纠错数据
│   ├── dedup_check.py                            # 训练集 vs Blind-100 图像 pHash 与拓扑指纹零泄漏校验
│   ├── reward_occt.py                            # ms-swift GRPO 自定义 Python Reward（复用跨平台沙盒 + trimesh）
│   ├── configs/
│   │   ├── sft_smoke_cuda24g.yaml                # 24GB CUDA 500 条冒烟配置
│   │   ├── sft_full_mi300x.yaml                  # 192GB MI300X 全量 LoRA SFT 配置（MAX_PIXELS=1048576）
│   │   └── grpo_mi300x.yaml                      # 192GB MI300X GRPO 配置（含 use_vllm=false 回退开关）
│   └── serve_vllm_rocm.sh                        # 魔搭 MI300X 启动脚本（显式锁定 MAX_PIXELS=1048576）
└── tests/unit/
    ├── test_deskew.py                            # [新增 2A] 旋正与 RenderFrame 左乘 M_inv 像素误差 <= 0.5px 单测
    ├── test_som_and_joint_adjust.py              # [新增 2A] 干扰点/漂移/无折线/top_x_offset 下平差归零单测
    ├── test_line_style_verifier.py               # [新增 2A] 实虚线翻转必检出 + 中心线/补漏线不误杀单测
    ├── test_sandbox_cross_platform.py            # [新增 2A] 沙盒契约解耦与超时/内存隔离单测
    └── test_scorer_anti_fake_green.py            # [新增 2A] 7 类变异 + --score-only 零 llm 导入单测
```

---

## 3. 模块一（2A）：Route 1 画法几何提准架构

### 3.1 基于 OX/OZ 轴的轻量仿射旋正与 `RenderFrame` 落盘逆映射（`vision/deskew.py`）

- **关闭旧旋正**：显式废弃 `preprocess.py` 中旧的投影方差旋正开关（`enable_deskew=False`），防止双重旋转。
- **适用边界与角度估计**：仅处理扫描/拍照引入的轻微平面歪斜（$0.3^\circ < |\theta| \le 5.0^\circ$）；$|\theta| \le 0.3^\circ$ 直接返回单位矩阵；$|\theta| > 5.0^\circ$ 保持原图并记录 `excessive_skew` 告警。在去字二值图上运行 LSD，筛选长度 $\ge 0.25 \cdot \min(W, H)$ 且倾角在 $[-5^\circ, 5^\circ]$ 或 $[85^\circ, 95^\circ]$ 的长线段，按长度加权取中位数角 $\theta$。
- **与 `view_regions.py` 衔接**：扩展 `recognize_views()` 支持直接传入旋正后的灰度图数组（消除 `orchestrator.py` 仅传文件路径导致预处理结果被丢弃的问题）。
- **坐标无损往返协议（关键修复 B1）**：
  - 生成无裁切扩画布仿射矩阵 $M_{\text{deskew}}$ 与精确逆矩阵 $M_{\text{inv}}$；
  - 求解管线（含 Route 1 锚点吸附/求解、Route 2 Verifier 与 `mark_context_edges()` 墨迹剥离）**全程在旋正坐标系下执行**；
  - 在写入 `solution.json` **之前**，统一将每个视图的 `RenderFrame` 左乘 $M_{\text{inv}}$：
    $$F_{\text{orig}} = M_{\text{inv}} \circ F_{\text{deskew}}$$
    直接写入 `contracts.py` 既有的 `RenderFrame.matrix`（2×3 仿射矩阵）并置 `mode="deskew_affine"`，同时将所有 `steps/traces` 中的像素坐标反投影回原图 `problem_px`。由此 `--score-only` 离线重算仅凭 `solution.json` 即可精确对齐原图真值（往返误差 $\le 0.5\text{px}$），无需持久化 `LoadedViewLayout`。

### 3.2 CV 全图候选点、轻量拓扑图与纯数字 Set-of-Mark 渲染（`vision/som_candidates.py`）

彻底替代一期“让 VLM 直接盲猜 `(x, y)` 像素坐标”的做法：

1. **全图几何特征与轻量邻接/共线图提取**（在旋正后 `clean_binary_mask` 排除 `text_boxes` 上执行）：
   - 复用 `anchor_snap.py` 中已验证的 `_fit_stroke()` 将 LSD 边拟合到笔迹中心线，**并将共线且间距 $\le \text{dash\_gap}$ 的虚线碎片合并为逻辑线段链**；
   - **重新注入 `view_regions` 检出的 `OX`/`OZ`/`45°` 导引线**（弥补 `separate_guides()` 从掩码擦空轴线导致 `b01` `O_axis` 失效的问题）；
   - **候选点 5 类来源**：(1) 线段交点（夹角正弦 $\ge 0.15$，允许端点外延 $\le 6\text{px}$ 覆盖微断线）；(2) 线段自由端点（距交点 $> 4\text{px}$）；(3) 孤立点连通域质心（面积 $4\text{–}120\text{px}^2$，圆度 $\ge 0.5$）；(4) `arcs.py` 圆心/椭圆中心与象限切点（大圆缺 `radius_hint_px` 时放宽至视图尺寸自适应检索半径，救 `b08/b09`）；(5) 投影线与 `OX`/`OZ` 导引线交点；
   - **输出轻量拓扑邻接表**：记录每个候选点之间的直连墨迹边存在性 `adj[u, v]`（含 `solid`/`dashed` 倾向）、点在线段上的共线成员关系 `collinear_groups` 及节点度数。
2. **聚类去重与密集图防拥挤**：
   - 半径 `4.0px` 合并邻近候选点（优先级：`intersection > circle_center > axis_point > isolated_point > endpoint`）；
   - 单视图超过 `40` 个候选时，按特征优先级 + 线段度数 + 距文字标号距离保留 Top-40，其余留存 `overflow_candidates` 供兜底。
3. **非遮挡纯数字 Set-of-Mark 渲染**：
   - 为避免标号前缀与画法几何字母（`f'`, `l'`, `t'`, `x'`）混淆，所有候选点统一使用**高对比纯色圆角底框 + 纯两位数字编号（`01..40`，附各视图编号坐标表）**；
   - 标注点画直径 `5px` 实心圆点，标签采用 8 方向无墨迹空白区避让算法 + `1px` 细引线指向精确点位，严禁遮挡原图字母标号。

### 3.3 VLM 选择题 + 轻量拓扑约束 + 门控线面先验联合平差（`vision/joint_adjust.py`）

1. **VLM 离散选择与先验协议**：快 VLM 输入「原题图 + 纯数字 Set-of-Mark 图 + 候选编号所属视图清单」，对每个命名锚点输出 Top-3 候选编号、置信度、`hidden_bracket` 及 `fallback_px`，**并同步输出已知线段/平面的拓扑连接（如多边形顶点环顺序、点在线上）与几何类型先验（水平线、正平线、铅垂面、水平面等）**。
2. **多边形环路墨迹重排（直击 `q07`）**：
   - 对所有声明闭合多边形/折线（如 `DEFG`），用 CV 邻接表 `adj[u, v]` 验证相邻顶点间是否存在真实墨迹边；若存在自交或缺边而另一排列满足全部相邻边均有墨迹支持（如将 `D-E-F-G` 纠偏为 `D-E-G-F`），自动重排顶点序列。
3. **像素空间显式残差 + 拓扑软约束 + 门控线面先验（关键修复 B4）**：
   - 严格沿用原图像素坐标系（原点左上，`+x` 向右，`+y` 向下），与 `anchor_snap.py` 及 `solvers/descriptive/pipeline.py` 完全一致：
     - 主-俯长对正残差：$r_x = x_i^{(F)} - \big(x_j^{(T)} - \Delta x_{\text{top}}\big)$（兼容 `top_x_offset_px` 水平偏移）；
     - 主-左高平齐残差：$r_z = y_i^{(F)} - y_j^{(L)}$；
     - 俯-左宽相等残差：有实测 `miter_lines_45`（轴交点 $(x_{\text{oz}}, y_{\text{ox}})$、斜率 $m$）时，$r_y = \frac{y_i^{(T)} - y_{\text{ox}}}{m} - (x_j^{(L)} - x_{\text{oz}})$；无折线（如圆锥 `q04/b08/b09`）时自动退化为多点相对深度差 $r_y = (y_a^{(T)} - y_b^{(T)}) - (x_a^{(L)} - x_b^{(L)})$（仅有单点时置 $w_y = 0$）；
     - **轻量拓扑软约束项 $E_{\text{topo}}(\mathbf{c})$**（不做全图 1-to-1 同构）：对题干声明的直连线段（如 `BC`）或共线关系（如 $B,C$ 在 `a'c'` 上），若选出的候选点对在 CV 图中既不连通也不共线（或发生保序反转），施加离散惩罚 $\lambda_{\text{topo}}$（用于救回 `q13` 标签对调、`b04` 误吸与 `b05` 端点错配）；
     - **带门控的线面几何先验项 $E_{\text{prior}}(\mathbf{c})$**：对 VLM 声明的水平/正平/侧平线与投影面平行/垂直面，先检查待拉平轴坐标差是否 $\le \max(8\text{px}, 0.012\cdot \min(W,H))$；仅在门控内加入平差并参与拉平，超限则忽略该先验并记录告警（防 VLM 误判强扭坐标）。
   - 最小化总能量函数：
     $$E(\mathbf{c}) = \sum_{i=1}^{M} -\log(\max(p_i(c_i), 0.02)) + \sum \frac{w_x r_x^2 + w_z r_z^2 + w_y r_y^2}{\sigma^2} + E_{\text{topo}}(\mathbf{c}) + E_{\text{prior}}(\mathbf{c}) \quad (\sigma = 6.0\text{px})$$
   - 使用 Beam Search（`beam_width = 32`）求全局最优候选组合。
4. **合并一次性精确归零（防下游 `1e-7` 精度冲突）**：
   - Beam Search 选定最优离散候选组合后，先校验最大投影残差是否 $\le \max(10\text{px}, 0.015\cdot \min(W,H))$（超限则报 `calibration_conflict`）；
   - 通过门禁后，调用 `adjust_orthographic_anchors()` 并将**所有通过门控的常坐标线面先验与 `coplanar` 约束合并为一个线性约束投影一次性精确归零**（解决 `q01` 因 `2.5px` 逃过 `2.0px` 硬阈值且避免先后投影互相破坏），保证传入 `utils/coords.py:recover_world_point(tolerance=1e-6)` 与 `polyhedra.py`（`1e-7`）时 100% 零冲突。

### 3.4 Route 1 下游 Schema 容错与求解器定向加固

1. **`q01` 填空槽位回填**：将 `polyhedra.py` 产出的平面/直线分类结果按 `slot.fill_slot or slot.id`（与 `grading_adapter.py` 对齐）写入 `SolveCandidate.text_answers`，并修正短 45° 折线斜率鲁棒估计；
2. **`q04` 圆锥解析崩溃与孤立点**：修复圆锥底圆半径/顶点提取的硬索引，补齐缺失字段明确报错，优化锥面孤立点局部连通域检索；
3. **`b06` (`KeyError: 'C'`) & `b07` (`float(None)`)**：在 `solvers/descriptive/pipeline.py` 加入严格 Pydantic 输入校验模型，缺关键点触发 1 次轻量重抽；为 `b07` 补齐“已知点面求垂线与真实距离”正向解析分支；
4. **`b04` & `b05` & `q12` 约束修复**：修复 `b04` `coplanar_completion` 角色标记多出 `extra: 1` 的问题；为 `b05` 放宽观测直线拟合容差；在提示与校验层禁止 `q12` 把未印在题图上的待求端点当作已知点输出；
5. **`q07` 交线可见性判反**：在 `planar_geometry.py` 补齐基于统一右手系（`-y` / `+z`）的深度遮挡交叉验证单测。

---

## 4. 模块二（2A）：Route 2 校验器、跨平台沙盒与路由加固

### 4.1 实虚线极性分离校验（`solvers/solid/line_style.py` + `verifier.py`，关键修复 B5）

1. **三态线型分离**：改造 `verifier.py:_paths()`，保留 `LineKind = Literal["solid", "dashed", "center"]`，极性检测**严格跳过 `center` 中心线**（因 `_strip_centerlines()` 已将其从 `obs` 擦除）。
2. **逐边墨迹连续性与虚线特征判定**：
   - 仅对扣除同视图可见边重叠段及所有边交点邻域（半径 `max(3px, 1.5 * stroke_width)`）后、净长 $\ge \max(24\text{px}, 3 \cdot \hat{p}_{\text{dash}})$ 的 HLR 边执行采样（法向容差 $\pm \max(2\text{px}, \text{stroke\_width})$）；
   - 计算墨迹占比 $\rho(e)$、有效空白段数 $k_{\text{gap}}(e)$（长度 $\ge 2\text{px}$）及墨迹段平均长度 $\bar{l}_{\text{ink}}(e)$：
     - **`style_flip_solid_on_dashed`（HLR 实线 vs 原图虚线）**：`kind == "solid"`，且 $0.25 \le \rho(e) \le 0.78$、$k_{\text{gap}}(e) \ge 2$、$\bar{l}_{\text{ink}}(e) \le 24\text{px}$（区分周期虚线与偶发断墨）；**对 `partial_known_views`（补漏线题）豁免此项**，避免误杀原图故意擦除的实线；
     - **`style_flip_dashed_on_solid`（HLR 虚线 vs 原图实线）**：`kind == "dashed"`，且 $\rho(e) \ge 0.90$、$k_{\text{gap}}(e) \le 1$（全视图生效，含 `partial_known_views`）。
3. **门禁与三色诊断叠图**：
   - 新增 `style_mismatch_ratio`（极性冲突边总长 / 参检边总长），**门禁要求 `<= 0.08`**，否则禁止判 `candidate_consistent`；
   - 红蓝叠图升级为**三色叠图**（蓝=原图漏检边、红=多余投影边、**橙黄=实虚线极性翻转边**），并在文本反馈中给出显式空间方位修正建议。

### 4.2 跨平台沙盒解耦（`sandbox_schema.py` + `sandbox.py`，关键修复 B2）

为支持魔搭 Linux CPU 与 MI300X 实例直接复用同一套沙盒运行数据合成与 GRPO 奖励计算：
- 将 `SandboxRequest` / `SandboxResponse` 及大小上限抽离至平台无关模块 `solvers/solid/sandbox_schema.py`，`worker.py` 仅导入 `sandbox_schema.py`；
- `sandbox.py` 按 `sys.platform` 分支：
  - **Windows**：保留现有 Win32 `_JobObject`（2GB 内存 + 单进程 + `KILL_ON_JOB_CLOSE`）；
  - **Linux/POSIX**：使用 `subprocess.Popen(..., start_new_session=True, preexec_fn=...)` 设置 `RLIMIT_AS (2GB)` 与 `RLIMIT_CPU`，超时通过 `os.killpg(pgid, SIGKILL)` 强杀整棵进程树，环境变量沿用最小白名单隔离。

### 4.3 路由加固、双端点客户端与 Best-of-N 采样（关键修复 B3）

1. **修复 `b18` 路由退化**：`router/classifier.py` 中快 VLM 返回非法 JSON 或超时时执行 **1 次轻量重试**；若仍失败进入启发式 fallback，放宽规则为 `first_angle` 且检出 $\ge 2$ 个有效墨迹框即默认进入 `solid_orthographic`（将不确定视图标入 `partial_known_views`），不再误拒为 `unsupported`。
2. **双端点配置与 vLLM 兼容（`config.py` + `llm/client.py`）**：
   - `AppConfig` 新增可选 tier 覆盖项 `FAST_LLM_BASE_URL` / `FAST_LLM_API_KEY`、`STRONG_LLM_BASE_URL` / `STRONG_LLM_API_KEY`（缺省回退全局），支持 Tier 3/4 消融时「Route 1 走云端快 VLM + Route 2 走魔搭自托管 8B」混跑；
   - 新增 `SOLID_BEST_OF_N`（云端默认 `1`，自托管 8B 默认 `4`）与 `SOLID_DRAFT_TEMPERATURE`（`N>1` 默认 `0.6`）；
   - `LLMClient.call_vision_json()` 新增 `temperature: float | None = None`；当 `STRONG_VLM_THINKING=off` 时不传 `extra_body`，并将不兼容字段回退条件扩为 `status_code in {400, 422}`。
3. **Best-of-N 初稿并行筛选（`solvers/solid/pipeline.py`）**：第 0 轮并发生成 $N$ 份 `CadQuery` 初稿，全部经沙盒 + 极性分离 Verifier 打分；任一达标立即早停，否则选综合分最高合法 B-Rep 进入 $\le 2$ 轮三色叠图自纠错。

### 4.4 `best` 基底回退修复与两段式物理锁定纠错（`pipeline.py` + `verifier.py` + `ast_guard.py`）

1. **零训练立即可落地的 `pipeline.py` 隐形缺陷修复**：
   - **基底不回退缺陷修复**：修复一期 `pipeline.py` 当某轮精修分数低于此前 `best`（如 `q08, q09, q17, b12` r1/r2 把外轮廓改崩）时仍沿用劣化代码进下一轮的 Bug——改为始终传回当前最高分 `best` 合法 B-Rep 的代码与叠图作为下一轮基底；
   - **全视图分项状态反馈**：不再仅把最差视图摘要塞进 `feedback`，而是在 `VerificationReport.summary` 中显式列出「已通过/外环已锁定视图」与「待修视图的局部差异」。
2. **外环轮廓独立指标（`verifier.py`）**：
   - 利用 `cv2.findContours(..., RETR_EXTERNAL)` 提取原图与 HLR 的最外环封闭轮廓并计算独立双向 Chamfer，在 `ViewChamferMetrics` 新增 `outer_recall_coverage`、`outer_precision_coverage` 与 `outer_aligned: bool`（需外环覆盖 $\ge 0.95$ 且 `p90 <= tau`）。
3. **两函数物理锁定模式（防“拆东墙补西墙”）**：
   - 放宽 `ast_guard.py` 顶层定义规则，允许同一份无装饰器代码包含 `def build_base_envelope():`、`def apply_features(base):` 与唯一入口 `def build_model(): return apply_features(build_base_envelope())`（保持原有调用限制不变）；
   - `SolidDraftPayload` 扩展 `patch_mode: Literal["full", "patch_features"] = "full"`、`base_envelope_code: str = ""`、`feature_patch_code: str = ""`；
   - **调度与自动解锁防死锁**：当上一轮 `all(m.outer_aligned for m in per_view.values())` 且总分 $\ge 0.85$ 时，下一轮切换为 `patch_features`，宿主物理锁定 `base_envelope_code` 仅让模型重写 `apply_features(base)` 并在沙盒前拼接；若连续 1 轮分数未提升，自动解锁回退 `patch_mode="full"`。

### 4.5 可选只读尺规对齐与补漏线警示辅助图（`vision/guide_overlay.py`）

- **严格视觉隔离红线**：保持 `image_bytes`、`view_crops`、`clean_binary_mask` 100% 原始不变，**严禁使用黑白虚线**，避免干扰 `verifier.py` 校验或被 VLM 误读为隐藏边；
- **渲染策略（开关 `ENABLE_GUIDE_OVERLAY`，默认在补漏线及多视图对齐题开启）**：额外追加 1 张独立只读图像，仅用 `1px` **半透明青色点线**标出 Top 4–6 个主轮廓极值突变角点的跨视图投影对齐线；针对 `partial_known_views`（`q18, b17, b18`），当完整视图特征突变穿过半已知视图且该线附近 `clean_binary_mask` 覆盖率 $< 15\%$ 时，以**半透明黄色警示带**标出疑似漏线区域。同步在 `synth_chinese_cad.py` 与 `build_refinement_pairs.py` 生成同款辅助图以消除训练/推理域偏移。

---

## 5. 模块三（2B / 2C）：Route 2 双源合成数据与 Qwen3-VL-8B 微调管线

### 5.1 双源混合合成数据引擎（魔搭长期 CPU 实例，目标 15,000–20,000 样本）

| 数据源 | 样本量 | 几何覆盖与代码来源 | 渲染与标注规范 |
| --- | --- | --- | --- |
| **源 A：自建参数化中国工图生成器**（`training/synth_chinese_cad.py`） | 10,000–12,000 条（若源 B 缺代码则扩至 15,000 条） | 覆盖 **8 大工图家族**：阶梯/倒角棱柱、斜切棱锥/棱台、开槽/斜截圆柱、半圆柱+凸台相贯、通孔/沉孔/肋板支架、燕尾槽/多级挖切组合体、正交圆柱相贯体、**补漏线不完整视图** | 严格第一角法、无尺寸、随机缺 1 视图（`front/top/left = 25%/35%/40%`）；按 `build_base_envelope()` + `apply_features(base)` 两段式规范输出 `CadQuery` + `STEP`，并在既有 `feature_summary` 字段同步生成 **$\le 150$ 字定式“形体分析法”短 CoT**（外包络比例 + 基本体 + 各截切/孔在已知视图的投影线索，仅增 120–250 tokens） |
| **源 B：Ortho2CAD / DeepCAD 改造数据**（`training/convert_ortho2cad.py`） | 5,000–8,000 条 | **P2-04 前置核验（关键修复 B7）**：优先核验 `AdityaJoglekar/Ortho2CAD` 是否自带合法 CadQuery 脚本或可由 DeepCAD JSON 确定性转译为 `def build_model()`；若仅含 STEP 无可用代码源，则改为从带 CadQuery 脚本的开源语料（如 `CAD-Recode` 公开脚本集）抽取，或将源 A 扩至 15k 并增加多步布尔随机组合复杂度 | 筛选面数 $\in [6, 30]$、无退化薄壁（最薄处 $\ge 2\%$ 包围盒）模型，丢弃全部尺寸与标题栏，按 `utils/coords.py` 第一角重渲染为缺一视图；`feature_summary` 仅填简短包络与操作计数（防规则生成假语义噪声） |

- **扫描域随机化增强（40% 样本）**：随机叠加轻度噪声、线宽抖动（`1–3px`）、各向异性缩放（`0.92–1.15`）、小角度旋转（$\pm 2^\circ$）与光照渐变。
- **防泄漏硬门禁（`training/dedup_check.py`）**：源 A 与 Blind-100 采用物理隔离的拓扑模板参数区间与独立随机种子；落盘前对全量训练集 vs Blind-100/Final-17 执行图像 pHash（汉明距离 $\le 6$ 剔除）与 B-Rep 归一化体积/面数/包围盒比指纹查重，确保 **0 泄漏**。

### 5.2 阶段 2B：Qwen3-VL-8B SFT（`ms-swift`，双卡防坑分工）

1. **基座与同分布对齐**：`Qwen/Qwen3-VL-8B-Instruct`，输入输出格式与线上 `pipeline.py` JSON 契约 100% 一致。
2. **两阶段数据混合（70% 初稿 + 30% 同分布三色叠图自纠错）**：
   - 先用 100% 初稿样本训 1 epoch 得 `sft-v0`；
   - **算力拆分优化**：在 MI300X 上用 `sft-v0` 对 4,000 条留出题批量生成候选代码落盘（~1–2h），随后交由**长期 CPU 实例**运行 `training/build_refinement_pairs.py`，**直接调用线上 `verifier.render_view_highlight_overlays()` 与 `build_solid_refinement_prompts()`** 构造 100% 同分布的三色叠图多轮自纠错样本；
   - 混合全量初稿 + 自纠错样本训练 2 epoch 得 `sft-v1`。
3. **算力与超参**：
   - **Step 0 上机预检（5 分钟）**：运行 `training/check_rocm_env.py` 验证 MI300X ROCm 7.2、PyTorch、FlashAttention、`ms-swift` 与跨平台 OCCT 沙盒；
   - **Step 1 冒烟（24GB CUDA，~2–3h）**：500 条样本，`ms-swift` LoRA `r=16, bf16, MAX_PIXELS=589824`，验收 loss 收敛、JSON 合规率与编译率；
   - **Step 2 全量（192GB MI300X，~10–15h）**：`ms-swift` LoRA `r=64, alpha=128`（`all-linear` + 视觉 projector），`global_batch_size=32, lr=1e-4`，**显式锁定 `MAX_PIXELS=1048576`（1024×1024）**，每 500 步存 checkpoint。

### 5.3 阶段 2C：几何奖励 GRPO（条件触发，192GB MI300X）

- **启动门槛**：仅当 `sft-v1` 在 Blind-100 Route 2 上满足 **编译率 $\ge 85\%$ 且通过率 $\ge 45\%$** 时启动。
- **组合几何奖励函数（`training/reward_occt.py`，关键修复 B7）**：
  - 经 8 进程跨平台沙盒池（`maxtasksperchild=20`，单题硬超时 `8s`）计算标量奖励 $R \in [0, 1]$：
    $$R = 0.10 \cdot \mathbb{I}_{\text{ast\&exec}} + 0.15 \cdot \mathbb{I}_{\text{valid\_brep}} + 0.45 \cdot S_{\text{3D\_geom}} + 0.30 \cdot S_{\text{2D\_style\_Chamfer}}$$
  - **高速防薄壁失真 3D 几何分 $S_{\text{3D\_geom}}$**：
    - 禁止逐点调用慢速 `BRepClass3d_SolidClassifier`；改为利用 `mesh_export.py` 导出三角网格，归一化至中心原点且最大边长为 `1.0`（**禁止旋转对齐**以惩罚方位错误），通过 `trimesh` 计算 **$0.5\cdot \text{Voxel\_IoU}_{48^3} + 0.5\cdot \text{Surface\_Chamfer\_Score}_{2048\text{pts}}$**（单次 $< 150\text{ms}$，兼顾实体体积与薄壁精度）；
  - **2D 全视图极性分 $S_{\text{2D\_style\_Chamfer}}$**：同时考核**全部三视图（含未知目标视图）**的实虚线分离 Chamfer F1，对极性翻转乘以 $\max(0, 1 - 2\cdot\text{style\_mismatch\_ratio})$ 强惩罚。
- **ROCm 7.2 工程防线**：`ms-swift rlhf --rlhf_type grpo`，`num_generations=4`，3k–5k 难例题，预计 **25–35h**；若 ROCm 7.2 下 vLLM colocate 异常，一键切 `use_vllm=false` 回退 PyTorch 原生生成。

### 5.4 推理服务对接与成本口径

- `training/serve_vllm_rocm.sh` 启动 OpenAI 兼容服务时，**显式锁定 `--mm-processor-kwargs '{"max_pixels": 1048576}'`** 与训练分辨率完全一致；
- `gongtu-v2` `.env` 双端点配置示例：
  ```dotenv
  # Route 1 / 路由走云端快模型
  FAST_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  FAST_LLM_API_KEY=<bailian-key>
  FAST_VLM_MODEL=qwen3-vl-flash
  # Route 2 走魔搭自托管 8B 微调模型
  STRONG_LLM_BASE_URL=http://<modelscope-endpoint>/v1
  STRONG_LLM_API_KEY=EMPTY
  STRONG_VLM_MODEL=gongtu-qwen3-vl-8b-grpo
  STRONG_VLM_THINKING=off
  SOLID_BEST_OF_N=4
  ```
- 成本统计双口径：同时汇报「魔搭免费额度下边际费用 \$0」与「按市面同规格 GPU 租赁价折算单题理论成本」。

---

## 6. 模块四（2A）：统一评测、防假绿与 5 档消融基建

### 6.1 统一 Runner / Scorer 分离（关键修复 B6）

- 统一 `final17` 与 `blind100` 运行目录契约（`run_manifest.json`、每题 `solution.json` + `telemetry.json` + 统一命名 **`overlay_scored.png`**、`eval_report.json`、`summary.html`）；
- **解耦导入链**：`cli.py` 在 `--score-only` 分支**严禁导入 `orchestrator.py`**，直接调用纯离线模块 `gongtu_v2.eval.scorer`；进程入口安装 `sys.meta_path` import guard，任何代码路径尝试导入 `gongtu_v2.llm` 立即抛出 `RuntimeError` 并由单测锁定。

### 6.2 裁判正反自检门禁（`tests/unit/test_scorer_anti_fake_green.py`，关键修复 B6）

分级固化为必过 CI 门禁：
1. **自有裁判（Blind-100 `eval/scorer.py`）**：全量真值 100% 满分 + **7 类负样本变异 100% 扣分且 `passed=False`**（删边、加边、实→虚、虚→实、水平/垂直镜像、平移超容差 `>6px`、缺 `render_frame` 或复用合法 `source_id` 伪造多余边）；
2. **只读外部裁判（Final-17 `gongtu-agent/app/grading/score_task.py`）**：锁定适配层契约测试（精确匹配正例通过 + 删边 / 线型翻转 / 镜像 / 缺 `render_frame` 等其支持的负例必判 `wrong`）。

### 6.3 分层 Blind-100 盲测集（`scripts/generate_blind_100.py`）

- **Route 1（40 题）**：Easy 12 / Medium 16 / Hard 12，覆盖点线面/共面/等长相交/等边三角形/两面交线与可见性/点面距离（带标尺）/圆锥表面/换面法，其中 **12 题（30%）**施加扫描退化（噪声 + $1^\circ\text{–}4^\circ$ 旋偏 + 5%–12% 各向异性）；
- **Route 2（60 题）**：Easy 18 / Medium 24 / Hard 18，覆盖棱柱截切/棱锥截切/圆柱开槽/相贯体/组合体/补漏线，其中 **18 题（30%）**施加扫描退化。

### 6.4 论文级 5 档消融矩阵（`eval/ablation.py`，隔离 SFT 与 Best-of-N）

消融汇总脚本自动分 **Route 1**（Tier 0→1→2）与 **Route 2**（Tier 0→1→2→3a→3b→4）两张主表输出 Markdown 与 LaTeX，严格隔离“微调收益”与“采样算力红利”：

| 消融档位 | Route 1 配置 | Route 2 配置 | 验证的核心科学问题 |
| --- | --- | --- | --- |
| **Tier 0：纯 VLM 基线** | 云端 VLM 直接出坐标（无吸附/无平差） | 云端强 VLM 直接出代码（`N=1`，无叠图纠错） | 通用 VLM 零样本上限 |
| **Tier 1：一期闭环基线** | 一期局部吸附 + 三等平差 | 一期沙盒 + 2 轮普通红蓝叠图（`N=1`） | 一期神经符号架构净增益 |
| **Tier 2：二期无训练升级** | OX/OZ 旋正 + SoM 纯数字选择题 + 联合平差 + 求解器加固 | 实虚线极性校验 + 三色叠图 + 路由修复（云端强模型，`N=1`） | 纯视觉/几何工程改进（零训练）的净增益 |
| **Tier 3a：二期 SFT（`N=1`）** | 同 Tier 2 | 自托管 `Qwen3-VL-8B-SFT`（**`N=1`** + 三色叠图） | **纯粹 SFT 权重**相对云端强模型的精度/耗时/成本对比 |
| **Tier 3b：二期 SFT（`N=4`）** | 同 Tier 2 | 自托管 `Qwen3-VL-8B-SFT`（**`Best-of-N=4`** + 三色叠图） | 推理期测试时算力（Best-of-N）的独立边际增益 |
| **Tier 4：二期 SFT+GRPO** | 同 Tier 2 | 自托管 `Qwen3-VL-8B-SFT+GRPO`（`N=1` 与 `N=4` 双报） | 几何奖励 RL（3D 几何 + 极性 Chamfer）的最终增益 |

---

## 7. 风险矩阵与 100 小时算力预算分配

### 7.1 关键风险与兜底预案

| 风险项 | 概率 | 影响 | 预案与防线 |
| --- | --- | --- | --- |
| **ROCm 7.2 上 vLLM / GRPO 视觉算子异常** | 中 | 阻断 2C | (1) `check_rocm_env.py` 5 分钟预检；(2) 24G CUDA 先冒烟排雷；(3) GRPO 支持 `use_vllm=false` PyTorch 原生回退；最坏保底以 Tier 3b（SFT + Best-of-N=8）交付 |
| **源 B（Ortho2CAD）缺直接可用 CadQuery 脚本** | 中 | 拖慢 2B | P2-04 首步核验代码可用性；不可用时无缝切至 `CAD-Recode` 公开脚本集或将源 A 参数化家族扩至 15k |
| **合成数据与真实扫描试卷（`final17`）存在域差距** | 中 | OOD 涨点弱 | 40% 训练集强制扫描退化增强；2B 中期在 `final17` 监控 OOD 泛化，必要时提至 60% |
| **SoM 在极密集图上标号拥挤误选** | 中 | Route 1 $<80\%$ | 限制 Top-40 + 8 方向避让纯数字圆角底框 + 联合平差容错；若 2A 后实测仍 $<80\%$ 再触发备选 Grounding 微调 |
| **GRPO 沙盒并发内存泄漏 / 奖励黑客** | 低 | 训练中断或失真 | 跨平台短命子进程池（`maxtasksperchild=20` + 8s 强杀）；奖励同时锁定归一化 3D（体素+表面点云）与全三视图极性 Chamfer |

### 7.2 魔搭算力预算分配表

| 实例 | 总配额 | 阶段用途分配 | 安全缓冲 |
| --- | --- | --- | --- |
| **CPU（8 核 32G）** | 长期有效 | 源 A+B 数据合成、4k 自纠错叠图渲染、Blind-100 生成、pHash 查重、离线 `--score-only` | 无上限 |
| **NVIDIA GPU（24G CUDA）** | 36 小时 | 500 条 SFT 冒烟（3h）+ Reward 联调（3h）+ 备用排查（10h） | 预留 20h |
| **AMD MI300X（192G ROCm）** | 100 小时 | 预检+全量 SFT-v0/v1（15h）+ 4k 推理（2h）+ GRPO 主训（35h）+ 消融评测（8h） | **预留 40h 缓冲** |

---

## 8. Codex-Worker 分阶段实施拆解（本地零算力任务优先 → 魔搭远程算力任务）

本规格获用户批准后，严格遵循 `codex-worker` 角色边界（Antigravity 编写 `.codex-tasks/<id>-spec.md` 与独立审阅/验收，Codex CLI 在工作树内编码与测试），按**是否依赖魔搭远程 CPU/GPU 环境**重排为两阶段 7 个原子任务包：

### 第一阶段：纯本地任务（零魔搭 CPU/GPU 环境依赖，主对话立即依次推进）

| 任务包 | 核心交付 | 独立验收门禁 |
| --- | --- | --- |
| **P2-01** | 跨平台沙盒解耦（`sandbox_schema.py` + POSIX 后端）、双端点 `AppConfig`/`LLMClient`、统一 `eval/runner.py`+`scorer.py`+`ablation.py`、`cli --score-only` 解耦 + 裁判正反单测 + `generate_blind_100.py`（本地生成 Blind-100） | `pytest` 全绿；`--score-only` 零 `llm` 导入；Blind-100 真值 100% 满分、7 类变异 100% 失败 |
| **P2-02** | Route 1：`vision/deskew.py`（`RenderFrame` 左乘 `M_inv`）+ `recognize_views` 数组输入 + `som_candidates.py`（合并虚线/注入导引线轻量拓扑 + 纯数字标号 + 半径修复）+ `joint_adjust.py`（环路重排 + 拓扑/门控先验平差 + 合并归零）+ `q01/q04/q07/q12/b04..b09` 修复 | 单元全绿（旋正往返误差 $\le 0.5\text{px}$）；Blind-100 R1（40 题）实跑目标 $\ge 80\%$ |
| **P2-03** | Route 2：`line_style.py` 三态极性校验 + 三色叠图 + `classifier.py` `b18` 修复 + `Best-of-N` + **`pipeline.py` `best` 基底回退与全视图反馈修复** + **`outer_aligned` 两段物理锁定** + **可选只读青色补漏线图（`guide_overlay.py`）** | `q02/b13` 极性翻转 100% 拦截且补漏线零误杀；`q08/b12` 不再越改越差；产出 **Tier 0 / Tier 1 / Tier 2** 消融基线 |
| **P2-04** | **纯本地离线 `training/` 脚手架与冒烟**：编写 `synth_chinese_cad.py`（含形体分析短 CoT + 两段式代码 + 青色辅助图）、`convert_ortho2cad.py`（代码源核验）、`build_refinement_pairs.py`、`dedup_check.py`、`reward_occt.py`（跨平台沙盒 + `trimesh`）、`check_rocm_env.py`、SFT/GRPO YAML 与 `serve_vllm_rocm.sh` | 本地 100 条小样本生成编译率 100% + 0 泄漏；`reward_occt` 单元测试全绿（含薄壁件与跨平台沙盒单测），随时可上传魔搭开跑 |

### 第二阶段：魔搭远程 CPU/GPU 任务（接入魔搭实例后依次执行）

| 任务包 | 依赖实例 | 核心交付与验收门禁 |
| --- | --- | --- |
| **P2-05** | 魔搭长期 CPU（8 核 32G） | 上传仓库后批产 1.5w–2w 双源数据集 + 跑通 `dedup_check.py` 0 泄漏校验 |
| **P2-06** | 24G CUDA → 192G MI300X + CPU | `check_rocm_env.py` 预检 → 24G 500 条冒烟 → MI300X `sft-v0` → CPU 渲染 4k 同分布三色叠图样本 → MI300X `sft-v1` → vLLM 服务上线并跑通 **Tier 3a / Tier 3b**（门禁：编译率 $\ge 85\%$ 且通过率达标） |
| **P2-07** | 192G MI300X（ROCm 7.2） | 执行 `grpo_mi300x.yaml` 几何奖励 GRPO → 跑通 **Tier 4** 与 5 档全量消融报表 + 结项报告（达到北极星指标：Blind-100 $\ge 75\%$，Final-17 可解题 $\ge 9/16$ + `q05` 诚实拒识，单题 $\le 45\text{s}$） |
