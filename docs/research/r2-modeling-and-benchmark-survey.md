# Mode D 科研深调研证据台账：R2 立体建模（正交工程图→3D CAD）与工图评测标尺

- **日期**：2026-12-07
- **调研范围**：(1) 2D 正交工程图→3D 参数化 CAD 重建（`gongtu-v2` Route 2 建模、自纠错、SFT/GRPO 与合成数据）；(2) 工程图与 CAD 重建评测基准、指标数学性质与防假绿/防泄漏机制（服务 `Blind-100 v2` 冻结与后续 R2 攻坚）
- **取证来源**：
  - 本地代码库只读审计：`codex-worker`（`read-only`, `high`，基线提交 `9604728`，详见 `.codex-tasks/mode-d-r2-eval-audit-summary.md`）与历史评测产物审计；
  - 学术文献检索与原文精读：使用 `scientific-literature` 技能（`literature-search-arxiv` + `literature-search-openalex`）下载并通读 8 篇核心 arXiv 原文 HTML 全文，结合 GitHub 仓库元数据与 `README` 核验。
- **使用条款声明**：本调研使用了 OpenAlex（<https://help.openalex.org/>）与 arXiv API（<https://info.arxiv.org/help/api/index.html>），引用或复用任何外部论文/代码/数据集前须核对其独立许可协议。

---

## 一、核心文献谱系表（Citation Lineage Table）

| 证据 ID | 论文 / 项目 | 时间 / 会议 | 原文链接 | OpenAlex 引用 | 核心方法与关键实证数据（原文核验） | 对 `gongtu-v2` R2 / `Blind-100 v2` 的直接启示 |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **E1** | **Ortho2CAD** *(Joglekar et al., CMU)* | 2026-08 arXiv v2 | <https://arxiv.org/abs/2607.08891> | — *(新)* | pythonOCC 第一角三视图+虚线+包围盒尺寸（100 万图）；Qwen3-VL-8B SFT + Dr.GRPO（序列级 GSPO + 3D IoU 奖励）+ 前沿 VLM 推理期自精修（`M=5` 语法修复 + `N=2` 视觉反馈 + 终选）。**实证**：DeepCAD SFT 域内 IoU `0.792`，但迁移至 F360Recon 跌至 `0.370`、人工标注风格跌至 `0.193`；RL 提至 `100%` 可执行、`0.560` F360Recon，但人工标注风格仍跌至 `0.300`；`GPT 5.5 ITS` 全场最高（`0.846 / 0.726 / 0.817 / 0.750`）。 | **击碎“纯 8B SFT 稳赢云端强模型”的乐观假设**：小模型 SFT/RL 对**图面视觉风格偏移**极度敏感；前沿模型 ITS（先 `M=5` 修语法、再多轮投影比对、末轮择优）在 OOD（如 `Final-17`）仍具压倒性优势。 |
| **E2** | **IterCAD** *(Wu et al., 复旦)* | ACM MM 2026 | <https://arxiv.org/abs/2608.24020> | — *(新)* | 将正交图→CadQuery 建模为多轮 `REVISE/STOP` 程序修复；通过结构化中间态 `ShapeSpec` 语义扰动构造 2.2 万条 `IterCAD-RS`；三阶段训练（S1 初稿 SFT → S2 `REVISE/STOP` SFT → S3 多轮轨迹 GRPO）。**实证**（CADExpert）：`Qwen3-VL-8B` S1 仅 `37.37%` IoU，**仅加 S2 反而跌至 `28.30%`**，加 S3 多轮 GRPO 后暴涨至 `85.10%`（Exec `97.31%`）；`Qwen3.5-9B` 达 `91.61%` IoU（Exec `99.33%`），且 `90.8%` 样本 2 轮内自适应早停。 | 1) `build_refinement_pairs.py` 缺少 **STOP 正样本**与**结构化语义扰动**；2) 混合精修 SFT 若不配多轮轨迹 RL 可能反伤单轮初稿；3) 其 `ms-swift` + 独立 HTTP CadQuery Reward Server 架构可直接规避 ROCm/OCCT 环境冲突。 |
| **E3** | **DrawScore** *(Chen et al., 电子科大 + HKU)* | 2026-11 arXiv v1 | <https://arxiv.org/abs/2611.24681> | — *(新)* | 提出**积分维数理论**：3D 体积 IoU 与表面 CD 对局部小特征（孔/槽）的误差权重按 $O(r^3)$ 衰减，表面 F1 按 $O(r^2)$，3D 尖边 ECD 漏掉圆柱等光滑轮廓线；**DrawScore** 在三视图 OCCT HLR **可见/隐藏线分离** 1D 投影曲线上施加高斯饱和惩罚，实现 $O(r^1)$ 线性敏感度，并取**三视图最小值** $\min_v F_1(v)$ 防稀释。**实证**：1,188 个 Agent 输出中，**IoU $\ge 0.95$ 的模型有 `18.9%` DrawScore $< 0.95$**（最低 `0.422`，槽开错面 IoU 仍 `96.85%`）；作为 RL 奖励可全面提分，而纯 Validity 奖励会劣化几何（F1 `0.307→0.191`）。 | **强力背书 `gongtu-v2` 的 2D HLR 极性分离评测路线**，同时暴露 `reward_occt.py` 现有配权隐患（45% $O(r^3)$ 3D 项 + 三视图均值），建议 RL 奖励提高 2D HLR 极性分离与最差视图权重，且禁止纯编译有效性奖励。 |
| **E4** | **Workflow-CAD** *(Fan et al., 清华 + 腾讯)* | 2026-11 arXiv v1 | <https://arxiv.org/abs/2611.38444> | — *(新)* | 挖掘工程师高层语义工作流（取代原子 API），配前置草图校验 + 后置校验与回滚；`Workflow-CAD-Bench` 含 50 道**第三角带尺寸三视图重建**，每题平均 7.0 条显式几何核查项 + 三向深度/厚度投影图评分。**消融实证**：工作流替换为原子 API 后总 Pass@1 从 `0.78` 跌至 `0.21`；在三视图赛道去掉规范坐标系（`canonical frames`）Pass@1 从 `0.84` 跌至 `0.64`（token 暴涨 3 倍），去掉语义面引用跌至 `0.70`，去掉后置校验回滚跌至 `0.80`。 | 虽强依赖 SolidWorks 不可照搬，但其**规范坐标系锁定**与**高层语义特征宏（如带自检/回滚的 CadQuery 特征原语）**对 R2 降错、省 token 极具启发。 |
| **E5** | **BenchCAD** *(Zhang et al.)* | 2026-05 arXiv v2 | <https://arxiv.org/abs/2605.10865> | — *(新)* | 17,900 个可执行 CadQuery 程序、覆盖 106 个工业零件族。**核心实证**：前沿模型常能还原粗外包络但丢失细部特征，且把扫掠/放样退化为简单拉伸；**SFT 与 RL 虽提升域内指标，但对未见零件族（unseen part families）泛化依然受限**。 | 直接支撑 `Blind-100 v2` 必须采用**家族级留出（family-held-out）**而非仅参数网格切分，否则无法区分“模板插值”与“真泛化”。 |
| **E6** | **Blueprint2CAD** *(Valverde et al.)* | WACV 2027 (LVR) | <https://arxiv.org/abs/2611.02433> | — *(新)* | `BlueCAD-30K`（基于 Zero-to-CAD 29,925 个单实体水密模型，OCCT HLR 六向投影）。**实证**：跨视角图-渲染对应验证 6 个零样本 VLM 仅 `0.52–0.67` 准确率且存在顽固 Yes/No 偏置；LoRA 微调虽略提分但加剧偏置且无法解决跨视角对应失败——**瓶颈在跨视图几何关系而非分辨率或主干**。 | 解释了为何 R2 在 `Blind-18` / `Final-17` 上极易出现“已知两视图对上、第三视图全错”：VLM 天然缺乏跨视图几何一致性先验，必须靠确定性投影约束/多视图校验兜底。 |
| **E7** | **SixthView** *(Khosravi et al., Meta)* | 2026-11 arXiv v1 | <https://arxiv.org/abs/2611.23891> | — *(新)* | 专攻**缺视图（隐藏视图）重建与唯一性验证**（602 个多立方体装配体）：对每道题穷举校验所有合法 3D 解产生同一目标视图。**关键实证**：**将多视图拆分为独立图像面板（separate panels）比拼成一整张图（merged sheet）准确率高 `6.7–11.1` 个百分点**；纯图像遮挡会引发多解歧义。 | 1) 为 `Blind-100 v2` 确立“缺一视图必须验证解唯一性（或如 `q18` 显式标注多分支 `policy=any`）”铁律；2) 印证 `gongtu-v2` 给 R2 同步输入独立视图裁片（`view_crops`）的必要性。 |
| **E8** | **OrthoLatentCAD** *(Zhou et al.)* | 2026-11 arXiv v1 | <https://arxiv.org/abs/2611.28646> | — *(新)* | 聚焦**无尺寸、含噪手绘三视图**（`Hand2CAD`：215K 合成 + 1,000 人工手绘），在正交规范平面上按共享坐标轴交换跨视图特征（模拟“长对正/高平齐/宽相等”），支持 1–3 视图输入且零真图微调即可泛化至手绘。 | 最接近中国工图“无尺寸+线稿噪声”设定的前瞻路线，验证了**沿共享投影轴显式对齐特征**对无尺寸多视图推理的价值。 |
| **E9** | **Drawing-Recode** *(Kim et al.)* | 2026-07 arXiv v1 | <https://arxiv.org/abs/2607.27558> | 1 | 分离提取几何层与标注文字层，通过交叉注意力 + `Annotation Grounding Loss` 对齐后生成参数化代码，在模拟扫描退化下稳定；局限在于仅基于 DeepCAD 简单拉伸且为人工模拟扫描。 | 佐证“几何/文字分层处理”在扫描退化下的鲁棒性（与 `gongtu-v2` `view_regions` 去字掩码思路一致），但仍未验证真实考卷扫描。 |
| **E10** | **CReFT-CAD** *(Niu et al., 复旦)* | 2025-05 arXiv v2 | <https://arxiv.org/abs/2506.00568> | — | 提出先课程 RL（是非题→选择题→CoT 参数化）再监督后调；**零信任核验发现**：其 `TriView2CAD` 实为**土木桥梁预制墩台固定 15 维参数表**，非通用机械 3D 建模；但其对比实证（实景测试集：CReFT `46.67%` vs 纯 SFT `36.15%` vs 基座 `13.47%`；加 CoT 后 `46.24% → 81.35%`）仍证实“纯 SFT 易死记硬背、课程 RL + CoT 利好 OOD”。 | **典型零信任防坑案例**：不可直接引入其数据集，但可借鉴“难度分层 RL 课程 + 显式 CoT”范式。 |
| **E11** | **CAD-Recode** *(Rukhovich et al.)* & **CAD-Coder** *(Guan / Doris et al.)* | ICCV 2025 / NeurIPS 2025 | <https://arxiv.org/abs/2412.14042> / <https://arxiv.org/abs/2505.19713> | 157 / 125 | CAD-Recode 奠定“100 万程序合成 CadQuery Python 脚本 + 轻量 LLM 解码器”范式；CAD-Coder 奠定“CoT + 几何奖励 GRPO”及 `GenCAD-Code`（147k DeepCAD→CadQuery 配对）数据底座。 | `training/convert_ortho2cad.py` 若需真实外部 CadQuery 源，**应优先核验 `GenCAD-Code` / `CAD-Recode` 开源脚本**，而非假设 `Ortho2CAD` 仓库自带通用多特征脚本。 |
| **E12** | **PlankAssembly** *(Hu et al.)* & **DeepCAD** *(Wu et al.)* & **3ViewSense** *(Zhan et al.)* | ICCV 2023 / ICCV 2021 / ICML 2026 | <https://arxiv.org/abs/2308.05744> / <https://arxiv.org/abs/2603.07751> | 34 / 556 / — | DeepCAD（178k 草图拉伸）是绝大多数 CAD 数据集源头但特征极单一（无斜截/相贯/倒角复合）；PlankAssembly 证明 Transformer 序列比硬几何反投影更耐输入噪声；3ViewSense 证明显式三视图心智模拟 + 宽松/严格混合 GRPO 奖励能提升 OOD 空间推理。 | 警示：DeepCAD 类工业零件缺少中国大学工图高频考点（斜切棱锥/圆锥/圆柱相贯线、半圆柱壳体截交、补漏线），**不可替代独立工图特征库**。 |

---

## 二、核心开源仓库审计表（Core Repo Audit Table）

仅抓取最核心 3 个仓库的 `README`、许可证与文件树做零信任核验（另附 2 个次核心对照）：

| 仓库 | 许可协议 (SPDX) | 活跃度 / 规模 | 实际公开资产（代码 / 权重 / 数据） | 隐藏依赖与对 `gongtu-v2` 复用评估 |
| :--- | :---: | :--- | :--- | :--- |
| **[AdityaJoglekar/Ortho2CAD](https://github.com/AdityaJoglekar/Ortho2CAD)** | **`NONE`（无开源协议！）** | 40★ / 29 files / `2026-11-02` | 完整 SFT (`train_qwen.py`) / GRPO (`train_grpo_f360.py`) / ITS (`test_api_infscaling_rewrite.py`) / pythonOCC 绘图脚本；HF 公开权重 `Ortho2CAD_SFT_RL` 与 100 万图纸 `Ortho2CAD_Orthographic_Drawings`（DeepCAD/F360/ZeroToCAD1m）。 | **严禁直接拷贝源码**（无 LICENSE 默认保留所有权利）；其 `f360rec` 仅含 STEP 无 CadQuery，DeepCAD/ZeroToCAD1m 需另下上游数据；且三视图均为全视图+包围盒尺寸，与 `gongtu-v2` 缺视图无尺寸存在明显分布差。 |
| **[KnowledgeXLab/IterCAD](https://github.com/KnowledgeXLab/IterCAD)** | **`Apache-2.0`** | 11★ / 1255 files / `2026-08-27` | 完整 `ms-swift` 改造源码、`train/cad_reward_server.py`（独立 HTTP 奖励服务）、SFT/RL 脚本与 `eval/`；HF 公开 `IterCAD_Data` 与 `IterCAD-RL` 权重。 | **高度可借鉴（Apache-2.0）**：其“训练环境 `itercad` + 独立 CadQuery HTTP 奖励服务 `cadquery`”解耦方案可直接解决 `gongtu-v2` 在 MI300X ROCm 上 `ms-swift` 与 `pythonOCC` 共存冲突的工程风险。 |
| **[UESTC-Simon/DrawScore](https://github.com/UESTC-Simon/DrawScore)** | **`Apache-2.0`** | 14★ / 20 files / `2026-11-19` | 极简纯 Python 3.12 包（`metric.py` / `projection.py` / `alignment.py`），基于 `build123d` (OCCT) + `Open3D`，提供 CLI 与 `score_drawscore()` Python API。 | **极高参考/复用价值（Apache-2.0）**：其“同可见性高斯饱和惩罚 + 重叠曲线合并 + 三视图取最小”数学定义可直接用于升级 `training/reward_occt.py`（注：其测试期选优依赖矢量输入，不直接替代 `gongtu-v2` 光栅 Verifier）。 |
| **[workflowcad/Workflow-CAD](https://github.com/workflowcad/Workflow-CAD)** | 见仓库声明 | `2026-11` | 论文代码与 `Workflow-CAD-Bench`（含 50 题三视图重建）。 | 强依赖商业软件 SolidWorks，不可直接接入 Linux/开源链路；仅借鉴其“规范坐标系 + 语义宏 + 后置回滚”设计思想。 |
| **[alexvalgui/blueprint2cad](https://github.com/alexvalgui/blueprint2cad)** | `Apache-2.0` / 数据 `CC-BY-4.0` | `2026-11` | `BlueCAD-30K`（29,925 个 Zero-to-CAD 水密单实体 + 六向 OCCT HLR DXF/PNG + B-Rep 元数据）。 | 仅做图-渲染检索/验证基准，不含 CadQuery 源码，但可作为高质量单实体水密 STEP 筛选标准参考。 |

---

## 三、评测协议与现状逐项 Diff 表（Evaluation Protocol Diff Table）

将外部 SOTA 论文协议与 **`gongtu-v2` 真实代码现状（经 Codex `9604728` 实测核验）** 逐行对齐：

| 维度 | 外部主流 SOTA（Ortho2CAD / IterCAD / Workflow-CAD） | `gongtu-v2` R2 真实任务目标与 `Blind-100 v2` 需求 | 现有 `gongtu-v2` 代码库的真实缺口（Codex 审计核验） |
| :--- | :--- | :--- | :--- |
| **输入视图与信息完备度** | **全三视图**（主/俯/左或右），且普遍带**包围盒或全特征尺寸标注**；`Workflow-CAD` 为**第三角画法**。 | **国标第一角画法**、**无尺寸标注**、**缺一视图**（仅给 2 视图，部分题甚至是 1 完整视图 + 1 缺线半已知视图 `omitted_stroke`）。 | `verifier.py:421-465, 574-591, 707-710` 对 `partial_known_views` 放松整张视图（仅算 recall、忽略 precision 与红线多余段），Codex 实测多余边在 partial 模式下以 **46.5% precision 拿到满分 `1.000`**！ |
| **物理退化与几何坐标变换** | 99% 为**无噪数字矢量光栅化**；仅 `Drawing-Recode` 做了轻量合成扫描，几乎无大角度手机透视斜拍。 | **Clean + A 档微残差（`±1°–4°`、`<=3%` 缩放）+ B 档手机斜拍（`5°–25°` 3×3 Homography + 保留完整纸张图框）**。 | `contracts.py:35` `RenderFrame` 仅存 6 参数 2×3 仿射；`deskew.py:61` 仅支持 `<=5°` 2D 旋正；`verifier.py:120, 642`、`grading_adapter.py:30`、`scorer.py:228` 全链路均假设仿射（`valid_frame` 甚至只测原点有限性）。 |
| **评测核心指标与误差敏感度** | 传统论文多用 **3D IoU / Surface CD**（$O(r^3)$ 衰减，漏检小孔槽）；**DrawScore (E3)** 证明需 1D HLR 可见/隐藏线分离 + 高斯饱和 + 三视图取 `min`。 | **2D 投影像素级线型分离评分**（`solid`/`dashed` 独立 recall/precision `>=0.98`，最差单段 `>=0.90`，`tol=5px`）+ 新增像素分位数（`p50`/`p90`/`max`）、极性翻转率、红蓝 Diff 叠图、`failure_stage` 与 `candidate_spread`。 | 1) `scorer.py:292` 计算了距离却丢弃了 `p50/p90/max`；2) `scorer.py:458` 叠图只画单色预测不画 GT Diff；3) 极性反转仅表现为 miss+extra 未单独统计，且已知视图 `5px` 豁免区可能掩盖近邻答线；4) `pipeline.py:341` 仅存 1 个候选，无法算 `candidate_spread`；5) `orchestrator.py:136` 将多阶段失败折叠为泛化 `kernel_failed`。 |
| **训练期奖励与推理期 Verifier 一致性** | `Ortho2CAD` 用纯 3D IoU（存在高 IoU 错槽风险）；`IterCAD` 用多轮轨迹复合奖励；`DrawScore` 用 1D HLR 曲线奖励。 | R2 需同时对齐**已知视图极性分离校验**与**目标未知视图正确性**。 | 1) `verifier.py:356` 几何对齐将实虚线混画；`line_style.py:53, 91-153` 跳过 `<24px` 边且丢弃 `checked_length_px`（Codex 实测 20px 实虚线画反返回 **`0 px checked / 0% mismatch`**！）；2) `reward_occt.py:40-172` 给 3D 归一化 IoU/CD 占 45% 权重、各视图独立居中且不惩罚多实体，与真实纸面评分脱节。 |
| **训练/测试隔离与去重门禁** | `BenchCAD (E5)` 证实必须测试**未见零件族**；`Blueprint2CAD (E6)` 按模型 ID 严格切分。 | `Blind-100 v2` 必须与 `training/` 严格隔离，且内部 `pHash > 6`、R2 拓扑碰撞 `= 0`、贴近中国大学工图特征。 | **高危泄漏已核实**：Codex 逐行比对证实 `training/synth_chinese_cad.py:51-105` 与 `scripts/generate_blind_100.py:238-318` / `generate_blind_18.py:395-532` **共用同一批构造模板**（仅错开参数区间），且 `dedup_check.py` 未纳入 `Blind-18`、不查训练集内部重复、也查不出模板同源。 |
| **历史实测性能基线（`outputs/`）** | `Ortho2CAD` GPT-5.5 ITS 在 3 视图有尺寸上达 `0.75–0.85` IoU；`IterCAD-Q3.5` 在有尺寸全视图达 `91.6%` IoU。 | `gongtu-v2` Phase 2 目标：Blind-100 R2 $\ge 70\%$，Final-17 $\ge 56.3\%$，单题 $\le 45\text{s}$。 | 实测 `phase2_tier2_blind18` R2 仅 **`2/9`（22.2%，均耗 `183.9s` / `31.7k` tokens）**，`phase2_tier2_final17` R2 仅 **`1/8`（12.5%，`q14`，均耗 `258.3s` / `33.9k` tokens）**，与 Phase 1 几乎持平——说明当前 R2 瓶颈远未打穿。 |

---

## 四、反例检索与事前验尸清单（Counter-Examples & Pre-Mortem）

### 4.1 经原文与本地代码核实的关键反例（Counter-Examples）

1. **反例 1（高 IoU 假满分 — `DrawScore` E3 + `gongtu-v2` `b13/q02`）**：
   - 论文反例：把两个槽错开到右面而非顶面，3D IoU 高达 **`96.85%`**，DrawScore 仅 `54.75%`；1,188 个输出中 `18.9%` 高 IoU 样本存在显著图纸线型错误。
   - 本仓反例：`phase2_tier2_blind18` 中 `b13` 与 `final17` 中 `q02` 已知两视图召回/精确率均达 **`99.5%–100%`** 被 Verifier 判 `candidate_consistent` 提前早停，结果未知目标视图彻底失败（`b13-top` 仅 `0.313`，多出 809.6 px 虚线）。
2. **反例 2（小模型 SFT 域外坍塌 — `Ortho2CAD` E1 + `BenchCAD` E5）**：
   - 论文反例：`Qwen3-VL-8B` 在 97.7 万条 `ZeroToCAD1m` 上做 SFT 耗 75h×4 H100，域内 IoU `0.617`，换到 DeepCAD 暴跌至 `0.132`，换到人工标注风格暴跌至 `0.131`；即使加了 100h×4 H100 RL，遇到人工标注风格仍从 `0.560` 跌至 `0.300`。
3. **反例 3（精修 SFT 反伤初稿 — `IterCAD` E2）**：
   - 论文反例：在 `Qwen3-VL-8B` 上仅做 Stage I（初稿 SFT）得 `37.37%` IoU，加入 Stage II（精修/停止 SFT）后单轮反降至 **`28.30%`**，必须配合多轮轨迹 GRPO（Stage III）才跃升至 `85.10%`。
4. **反例 4（纯编译有效性奖励劣化几何 — `DrawScore` E3 Table 2）**：
   - 论文反例：RL 若只奖“能编译出合法实体”，有效率从 `75.2%` 升至 `86.9%`，但表面 F-score 从 `0.307` 暴跌至 **`0.191`**（模型学会输出极简方盒子骗分）。
5. **反例 5（本仓 Verifier 静默放行 — Codex 内存复现）**：
   - `partial_known_views` 放松精度检查导致 `46.5%` 精度的多余边拿 `1.000` 满分；`line_style.py` 跳过 `<24px` 边导致 20 px 实虚线翻转报 `0% mismatch`；`patch_features` 物理锁文本却未在拼接后复验外轮廓是否被改坏。

### 4.2 事前验尸（Pre-Mortem）：假设 2 个月后 R2 攻坚与 `Blind-100 v2` 宣告失败，最致命的 5 个原因

1. **死因 1（同源模板自嗨 / Self-Synthetic Illusion）**：`Blind-100 v2` 与 `training/synth_chinese_cad.py` 仍共用同一批特征构造模板，8B 微调模型在 `Blind-100 v2` 上跑出 80% 虚假高分，却在 `Final-17` 真实考卷上继续徘徊 10%–20%（重演 `Ortho2CAD` 域外坍塌）。
   - **对冲机制**：`Blind-100 v2` R2 的 60 题必须做**家族级/构造序列级留出（family-held-out）**，独立于 `synth_chinese_cad.py` 编写或由外部教材题抽象，并标注 `split_type`（`held_out_family` vs `parametric_interp`）。
2. **死因 2（缺视图多解歧义污染标尺）**：在无尺寸、仅给 2 视图（或补漏线）条件下，合成出的某些 `Blind-100 v2` 题目存在多个合法 3D 解对应不同第三视图，导致正确模型被判错、标尺失去公信力（`SixthView` E7 与 `q18` 已实证）。
   - **对冲机制**：`Blind-100 v2` 冻结前的“可解性体检”必须检验每道缺视图/补漏线题在已知像素线索下的理论唯一性（如隐藏虚线是否完整约束内部孔槽深度/贯通性；若存在合法多解则显式改题消除歧义，或标为多分支）。
3. **死因 3（Tier B 透视把评测与求解耦合打爆）**：若 `RenderFrame` 仅粗暴塞一个 3×3 矩阵字段，却未统一整页透视矫正坐标系、曲线采样重投影与 `valid_frame` 全页角点校核，会导致 Oracle 或 Scorer 在 B 档斜拍下出现系统性误差，且当前 `main`（无四点矫正）在 B 档得 0 分掩盖 Clean/A 档真实进步。
   - **对冲机制**：严格按 `Clean / Tier A / Tier B` 三档分拆报告指标，并在 `contracts.py` + `grading_adapter.py` + `scorer.py` 一次性版本化 `clean↔problem` 3×3 Homography 契约，以全页四角重投影误差验证 + Oracle `100/100` 闭环验收。
4. **死因 4（Verifier 与 RL Reward 双重奖励黑客）**：训练期 `reward_occt.py` 继续重押 $O(r^3)$ 3D IoU 且不罚多实体、推理期 `verifier.py` 继续保留 `partial_known_views` 零精度门禁与 `<24px` 极性盲区，模型会迅速学会“凑外轮廓+画错小孔槽/画反虚线”绕过校验。
   - **对冲机制**：后续 R2 阶段升级 `reward_occt.py` 借鉴 `DrawScore`（提高 1D HLR 可见/隐藏线分离权重 + 视图 `min` 聚合 + 单实体门禁），并修补 Codex 定位的 4 项 Verifier 静默放行漏洞。
5. **死因 5（押错模型路线，算力耗尽仍打不过 ITS）**：若跳过 `Ortho2CAD (E1)` / `IterCAD (E2)` 教训，直接把 MI300X 配额砸在“纯单轮合成 SFT + 简易单轮 GRPO”上，既损失云端前沿模型 ITS 的 OOD 上限，又因缺 `STOP` 样本与多轮轨迹 RL 导致 8B 精修越改越差。
   - **对冲机制**：先用冻结后的 `Blind-100 v2` 跑清 `main` 基线与 Error Analysis；R2 提准分两条腿——(1) 零训练高杠杆升级（拆分语法修复循环 `M=5` + 修 Verifier 极性/partial 漏洞 + 独立视图面板输入 + 规范坐标系/语义宏）；(2) 若上 MI300X 微调，采用 `IterCAD` 独立 HTTP CadQuery 奖励服务 + `STOP/REVISE` 扰动对 + 多轮轨迹 GRPO + `DrawScore` 风格奖励 + 扫描风格增强。

---

## 五、设计证据绑定清单（供进入 Mode C `Blind-100 v2` 规格时直接引用）

| 拟定设计决策 | 绑定证据 ID | 落地约束 |
| :--- | :--- | :--- |
| **`Blind-100 v2` R2 独立 60 题（家族级留出 + 禁止复用 `synth_chinese_cad.py` 模板）** | `E1`, `E5`, `E12`, Codex 审计 §2 | 杜绝模板同源泄漏；覆盖斜截棱柱/棱锥/圆柱/半圆柱壳、正交/偏心圆柱相贯、燕尾槽/肋板支架、双极性（实线+虚线）补漏线。 |
| **缺视图/补漏线唯一可解性门禁** | `E7 (SixthView)`, 本地 `q18` | 冻结前逐题校验已知两视图（含虚线）是否唯一确定第三视图；补漏线题同时覆盖实线与虚线省略且不破坏外轮廓。 |
| **三档物理退化（Clean / A 档微残差 / B 档有框 3×3 Homography）分档统计** | `E1`, `E9`, Codex 审计 §3 | 扩展 `RenderFrame` 支持 3×3 Homography（向后兼容 2×3），`valid_frame` 校验全页四角逆映射；Oracle 100/100 必过。 |
| **评测器 4 项诊断增强（红蓝黄 Diff、`p50/p90/max` + 极性翻转率、`failure_stage`、`candidate_spread`）** | `E3 (DrawScore)`, Codex 审计 §1 & §3 | 保留已选候选 vs `reference-best` 双口径；新增 `checked_length_px` 与极性翻转方向统计，彻底消除 `0% mismatch` 假阴性。 |
| **后续 R2 求解器与训练路线调整（不在本标尺冻结阶段改求解器）** | `E1`, `E2`, `E3`, `E4`, `E6`, `E7` | 下阶段优先修 Verifier 4 处漏洞 + 独立语法修复环 + 语义特征宏；微调阶段改用 `DrawScore` 风格 2D HLR `min` 奖励 + `IterCAD` HTTP 奖励服务与 `STOP/REVISE` 多轮轨迹 RL。 |


---

## 六、补充专题：`Blind-100 v2` R1（画法几何 40 题）深调研与本地审计

- **补充日期**：2026-12-08
- **取证来源**：
  - 本地代码与实测产物只读审计：Codex CLI（`read-only`, `high`，详见 `.codex-tasks/mode-d-v2-r1-audit-summary.md`），并在内存中完整重算了 `outputs/phase2_tier2_blind100_r1_grad/` 全部 40 题的判分决策与 40 张图全部 `pHash`；
  - 学术文献原文核验：`literature-search-arxiv` + `literature-search-openalex`（精读 `UVDoc`, `DeepLSD`, `Set-of-Mark`, `GeoEval` 原文）。

### 6.1 R1 外部文献谱系补充（透视矫正与几何图示解析）

| 证据 ID | 论文 / 项目 | 时间 / 会议 | 原文链接 | OpenAlex 引用 | 核心实证结论（原文核验） | 对 `Blind-100 v2` R1 与 Tier A/B 的直接约束 |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **E13** | **UVDoc** *(Verhoeven et al., ETH Zurich)* | SIGGRAPH Asia 2023 | <https://arxiv.org/abs/2302.02887> | 50 | 提出文档展平后的**直线保直性（line straightness）指标**，并明确指出基于文本行纹理流的方法在**稀疏文本文档**上失效；神经网格展平（UVDoc/DocTr）擅长曲面褶皱但会引入局部非线性弯曲。 | **B 档（`5°–25°` 平面斜拍）必须坚持有框四点 3×3 Homography**而非神经网络非线性展平：单应变换在数学上严格保直（直线映为直线，0 曲率畸变），满足画法几何“长对正/高平齐/宽相等”零弯曲要求。 |
| **E14** | **DeepLSD** *(Pautrat et al., ETH Zurich)* | CVPR 2023 | <https://arxiv.org/abs/2212.07766> | — | 实证传统梯度 LSD 在清晰图上达亚像素精度，但在**光照渐变与噪声下极易断线/漏检**；纯深度线框检测器（HAWP）则泛化差且端点不准；提出基于线吸引场 + 灭点联合优化的混合思路。 | 解释了 `gongtu-v2` 现有纯梯度 LSD 在 A 档光照渐变/噪点下易漏检 `OX`/`OZ` 导引线（见下表 `b017/b025`），为后续 B 档灭点/图框直线检测提供参考基线。 |
| **E15** | **Set-of-Mark (SoM)** *(Yang et al., Microsoft)* | 2023 arXiv v2 | <https://arxiv.org/abs/2310.11441> | 1,036 | 量化证实自由坐标回归极差（RefCOCOg `25.7` vs SoM `75.6`），同时揭示两大硬约束：(1) **上游提议上限**（预测提议 `75.6` vs GT 提议 `90.1`，漏点不可恢复）；(2) **标号类型冲突**（Sec 4.4：含数字题图叠数字标号会混淆，含字母图叠字母会混淆）。 | 背书 `gongtu-v2` R1 在字母标注图上使用纯数字 `01..40` 标号，但警示**带毫米标尺数字（如 `30mm`）的 R1 距离题**须确保标号避让标尺文字且上游候选点提取在 A/B 档下不得漏检。 |
| **E16** | **GeoEval** *(Zhang et al.)* & **PGDP5K** | 2024 / 2022 | <https://arxiv.org/abs/2402.10104> / <https://arxiv.org/abs/2205.09947> | — | 证实显式几何图示结构描述可显著拉升模型几何解题率（GPT-4V `+5.33%`，WizardMath-7B `+18.73%`），且未见复杂/逆向几何题（`GeoEval-hard`/`backward`）是主要断崖区。 | 对应 `Blind-100 v2` R1 需补入**逆向求点距离题（`q05` 类）**与**文字分类填空槽（`q01` 类）**，防止仅测简单正向题造成虚假高分。 |

### 6.2 本地 Codex 审计：R1 `scan_degraded` 失败归因（`phase2_tier2_blind100_r1_grad`）

Codex 对 `phase2_tier2_blind100_r1_grad`（`30/40`：`clean 27/28`, `scan_degraded 3/12`）全部 40 题做确定性重放后，证实 **12 道退化题中 0 道符合 A 档（全部注入了 5.27%–10.73% 无框单轴压扁），且 9 道退化失败题的旋转均已成功旋正（误差 `<= 0.007°`）**：

| 失败样本 | 数量 | 实测根因归类（Codex 重放证实） | 对 `Blind-100 v2` 设计的直接意义 |
| :--- | :---: | :--- | :--- |
| `b014`, `b022`, `b038` | 3 | **v1 人工单轴大压扁导致物理尺度失真**：6 个几何视图槽**全部通过**，仅因水平标尺无法校正 5%–11% 的垂直轴压扁，导致距离填空偏差（实测 `33.4/30.1`、`28.6/30.9`、`31.1/34.6 mm`，精算压扁理论值与模型输出吻合）。 | **直接坐实 v1 无框大压扁是无效伪难题**：A 档必须将单轴缩放严格收紧至 `0.97–1.00`（`<=3%`），B 档必须带完整矩形图框供四点透视拉正。 |
| `b004`, `b013`, `b029` | 3 | **v1 人工单轴大压扁破坏等长/等边几何约束**：用精确真值锚点重放，清晰图全过、注入 5%–11% 压扁后复现完全一致的分支拒绝/前视图失败（`b013/b029` 另附缺 `C` 规划告警）。 | 同上；证明 v1 退化失败中 **6/9（66.7%）纯属 v1 非物理压扁伪影**。 |
| `b017`, `b025` | 2 | **退化下漏检 `OX` 导引线基准（`y=0`）**：`view_regions` 未检出水平轴/折线，仅替换真实 `OX` 即可把 `AB` 参数从 `2.398/1.424` 救回 `0.567/0.405`（另发现 `b017` `bounded_ab` 字段嵌套在 `transversal` 下未命中顶层校验）。 | 暴露了真实 A 档（光照渐变+噪点）下 `view_regions` 检轴的脆弱性（与 `DeepLSD` E14 结论一致），`v2` 必须保留 A 档全家族覆盖以持续检验。 |
| `b018`（退化）, `b034`（清晰） | 2 | **交线可见性对重构多边形微漂移敏感**：实线与交点全部匹配，仅俯视图虚线召回/精确率跌至 `0.65/0.23` 与 `0.67/0.85`；替换精确多边形即全过。 | 清晰题 `b034` 同样触发，说明是几何可见性边界敏感度问题，非退化独有。 |

### 6.3 本地 Codex 审计：R1 题族缺口、去重误撞与 Homography 契约

1. **R1 8 大题族相对 `Final-17` / `Blind-18` 的精确盲区与契约缺口**：
   - **圆锥表面投影（`cone_surface_projection`）**：v1 仅含竖直圆锥 + 主视图单向给点；缺失**俯/左视图给点（`b08`）**、**竖直圆锥轮廓线前后切换分支（`b09`）**、**水平轴圆锥 + 先水平后竖直折线 + 实虚分段俯视图（`q04`）**。**契约缺口**：`Curve2D` 当前会丢弃 `branch_sign`，且无显式分支符号时 `cone_assembly` 可能把整条折线归入单一分支。
   - **平面交线（`plane_intersection`）**：v1 仅含三角形×三角形；缺失**三角形×四边形（`q07`）**、**特殊位置水平圆盘×正垂面三角形（`q13`，含积聚端点、第三视图与隐藏圆弧）**。**契约缺口**：`planar_geometry.py` 尚无圆盘边界与圆弧遮挡契约（`test_phase2_capture_replay.py:472` 对 `q13` 甚至显式断言 `underdetermined`）。
   - **四面体投影（`polyhedron_projection`）**：v1 缺失 4–5 个**线面位置分类文字填空槽（`b01`/`q01`）**（求解器 `polyhedra.py` 已实现）。
   - **点面距离（`point_plane_distance`）**：v1 仅有正向带标尺求 `KH`，缺失**逆向已知距离求点（`q05`）**与**无标尺诚实拒识 `blocked_scale` 预期状态检验**（盲测 `scorer.py` 尚无 `expected_status` 判分分支）。
   - **等边三角形（`equilateral_in_plane`）**：v1 仅测铅垂面（`b06`），缺失**一般位置平面双解法构造（`q11`）**。
2. **R1 全图 `pHash` 误撞实测**：Codex 重算 v1 全部 40 道 R1 题的 `image_phash`（780 对），**42 对距离 `<= 6`**（其中 **7 对 `pHash` 完全相同**，如 `b001` 槽位 `173` 与 `b009` 槽位 `85`，尽管 SHA-256 全部不同且均为清晰题）。证实 R1 白底细线图不能仅靠全图 `pHash` 强卡内部去重，必须采用 **归一化分视图图形 ROI `pHash`（剔除文字/页边距/图框）+ 同家族参数槽最小间隔 + 构型签名（分支序/已知视图/可见性切换/解法/标尺证据）**。
3. **R1 在 B 档 3×3 Homography 下的契约缺口**：`RenderFrame` 拒绝 9 系数矩阵且静默忽略 `homography` 字段；`valid_frame` 仅校验原点往返有限性；`point_coverage` 检查距离与可见性但忽略点名标签；`lesson_builder.py:247` 圆弧仅做定角离散，在 `5°–25°` 透视下需改为按像素弦高误差上限自适应离散。

### 6.4 补充设计证据绑定（R1 专项，供 Mode C 引用）

| 拟定 `Blind-100 v2` R1 设计决策 | 绑定证据 ID | 落地约束 |
| :--- | :--- | :--- |
| **R1 维持 40 题（8 家族 × 5 题），按槽位补齐 `Final-17` 盲区** | Codex R1 审计 §1, `E16` | 显式保留槽位覆盖：竖/横放圆锥轮廓切换折线（含先水平后竖直路径）、三角形×四边形 & 特殊位置圆盘×三角形交线、四面体分类文字填空、一般位置平面双解法、逆向距离 + 无标尺 `blocked_scale` 拒识题（拒识率与几何率分列）。 |
| **R1 退化配额采用 `28 Clean / 8 Tier A / 4 Tier B`（全 8 家族各含 1 道 A 档，B 档单列）** | Codex R1 审计 §2, `E13`, `E14` | 彻底淘汰 v1 5%–12% 无框单轴压扁；A 档严格 `±1°–4°` + `0.97–1.00` 缩放 + 光照/噪点；B 档 `5°–25°` 3×3 Homography + 完整矩形图框，保证直线严格保直。 |
| **R1 内部去重采用“图形 ROI `pHash` + 参数槽间距 + 构型签名”三重门禁** | Codex R1 审计 §3 | 全图 `pHash > 6` 仅用于跨集防泄漏与 R2 内部去重；R1 内部用剔除文字/边距/图框的归一化分视图 ROI `pHash` + 参数槽间距 + 构型签名，彻底消除 `b001/b009` 式白底细线误撞。 |
| **升级 `RenderFrame` 3×3 Homography 契约 + 圆弧弦高自适应离散** | Codex R1 审计 §3, `E13` | `valid_frame` 升级为全页域分母/条件数与多点逆映射校验；B 档圆弧按像素弦高误差离散；Oracle 须覆盖 `100/100`（含精确 B 档逆变换与负样本变异拦截）。 |
