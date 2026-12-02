# 工图解题系统 v2 架构决策记录（Decisions）

- 日期：2026-12-02
- 状态：已完成两轮用户选型 + 独立架构审阅修订，待用户最终批准后随 M0 落盘至 `c:\Users\guff\Desktop\gongtu-v2\docs\decisions-gongtu-v2.md`
- 关联设计规格：[2026-12-02-gongtu-v2-mvp-design.md](file:///C:/Users/guff/.gemini/antigravity/brain/8cbb8f93-8987-4311-ad70-4b7aa2447107/2026-12-02-gongtu-v2-mvp-design.md)

---

## D1. 项目物理隔离与只读基准边界
- **结论**：新建独立仓库目录 `c:\Users\guff\Desktop\gongtu-v2`；绝不修改原仓库 `c:\Users\guff\Desktop\gongtu-agent`。评测考场（`app/grading/` 与 `data/eval/final_exam/` 18 题 / 47 计分项 + 1 前置项）在运行时通过只读路径参数 `--benchmark-root` 引用，求解侧代码禁止导入或读取答案图与 `grading/` 目录。
- **理由**：彻底隔离 v1 遗留包袱，同时保持考场评分口径完全不变，确保 v1 与 v2 可客观对比。

## D2. 题型三路分治架构（经审阅补齐边界）
- **结论**：入口先经轻量多模态题型路由，分三路独立求解：
  1. **路 1（画法几何 + 命名多面体/解析曲面，覆盖考场 9 题：`q01, q04, q05, q06, q07, q10, q11, q12, q13`）**：VLM 语义锚点（支持命名顶点、括号隐藏标记、填空槽位）+ 局部 OpenCV 亚像素吸附 → 确定性几何数学求解（复用原 `point_line_plane.py`、`polyhedra.py` 分类器、`surfaces.py` 圆锥解析求解与 `construction_planner.py`）。
  2. **路 2（立体截交/相贯 + 组合体三视图，覆盖考场 9 题：`q02, q03, q08, q09, q14, q15, q16, q17, q18`）**：强 VLM 生成受限白名单 `CadQuery` 代码 → 双层隔离沙盒执行 + 统一第一角 OCCT HLR → 已知视图对齐（支持扫描各向异性容忍）+ 双向像素距离场（Chamfer）+ 红蓝叠图闭环自纠错（≤2 轮）+ 原图墨迹 `role="context"` 剥离。
  3. **路 3（机件表达剖视/断面 + 标准件 + 零件图）**：三期扩展，一期仅预留路由枚举与 `AnnotationExtractor` / `SectionSolver` 协议。
- **理由**：独立审阅指出 `q01`（命名三棱锥+5 项填空）与 `q04`（圆锥表面点与折线 8 槽）需要命名对象/分类器/解析曲面支持，归入路 1 可保证 18 题考场全闭环、无盲区。

## D3. 立体三视图路线（路 2）跳过整图矢量提线，改用双向像素距离场 + 上下文墨迹剥离
- **结论**：路 2 仅复用 `view_regions.py` 切视图框与去字掩码（保留 `q08` 分裂、`q15` 断续笔迹恢复、`q16` 中心轴待补区识别），彻底弃用 `pipeline.py`（`HoughLinesP`）整图提线段；已知视图校验采用「双向像素距离场（Chamfer / `cv2.distanceTransform`）+ 红蓝叠图」驱动 ≤2 轮自纠错；并在输出端对已知/半已知目标视图用距离变换剥离已印笔迹为 `role="context"`。
- **理由**：测量报告证实 `pipeline.py` 近半候选落在文字区（1325/2773）、端点中位误差 `5.12px`、虚线全错标 `solid`。距离场天然鲁棒；而原图墨迹剥离可避免 `q03-2/q09-2/q18-1` 在 3D 正确时触发考场 `extra marks` 误杀。

## D4. 画法几何路线（路 1）采用「VLM 语义锚点 + 局部 OpenCV 亚像素吸附」
- **结论**：路 1 复用 `view_regions.py` 分框、去字与投影轴分离；由快 VLM 读题干并定位命名点/线/圆锥/约束的粗略像素锚点，再在局部窗口内调用 OpenCV（LSD + 交点/端点 + 孤立点质心 + 按需 `arcs.py`）做亚像素吸附与三等投影轴平差，随后送入确定性数学求解器。
- **理由**：将搜索范围限定于语义锚点局部窗口，规避整图文字误检与跨视图粘连，同时为数学求解提供亚像素精度输入。

## D5. 外部开源方案分期取舍（Ortho2CAD / PlankAssembly / eDOCr2）
- **结论**：
  - `AdityaJoglekar/Ortho2CAD`（Qwen3-VL-8B 权重，Qwen License）：**一期不引入权重**，借鉴其验证有效的「通用 VLM 生成 CadQuery + 投影回看自纠错」架构；二期视通用 VLM 在无尺寸组合体上的失败分布，按需改造其 `pythonOCC` 数据脚本去尺寸微调。
  - `manycore-research/PlankAssembly`（AGPL-3.0）：强传染协议且仅限轴对齐板件，**不引入代码**。
  - `javvi51/edocr2`：面向带尺寸/GD&T 零件图，**三期引入**，一期仅预留 `AnnotationExtractor` 协议槽位。
- **理由**：避免一期为有分布偏移（带尺寸全三视图）的 8B 模型搭本地 GPU 推理栈，优先跑通端到端高杠杆闭环。

## D6. 统一单 Python 3.12 环境 + Windows 安全短命子进程
- **结论**：`gongtu-v2` 统一使用 `uv` 管理的单一 Python 3.12 环境（锁定 `cadquery==2.8.0`、`cadquery-ocp==7.9.3.1`、`opencv-python-headless`、`numpy`、`pillow`、`openai`、`pydantic`、`pytest`）；LLM 生成的 `CadQuery` 代码必须经短命隔离子进程（`-I -B`）执行。
- **经实测修正的 Windows 环境约定**：实测空环境 `env={}` 会因 `ezdxf` 读取用户家目录导致 `import cadquery` 100% 崩溃；改为构造最小白名单环境（仅保留 `SYSTEMROOT`，并将 `TEMP`/`TMP`/`USERPROFILE`/`XDG_CONFIG_HOME` 全部指向本次短命 `tmp_dir`，零密钥/零真实 HOME 透传），由父进程挂载 Windows `JobObject`（2GB 内存封顶 + `KILL_ON_JOB_CLOSE` + `ACTIVE_PROCESS=1`）+ 25s 硬超时。

## D7. 大模型三级快慢分离路由与延时预算
- **结论**：目标单题总耗时 ≤ 90~120s，所有模型名与推理参数经 `.env` 配置：
  - **快模型（关长思考，≤10s）**：题型路由、题干解析、路 1 锚点抽取。
  - **强模型（中度推理预算，≤40s）**：路 2 `CadQuery` 初稿建模。
  - **自纠错（最多 2 轮，早停触发）**：仅在沙盒报错或 Chamfer 未达标时触发，只传裁剪已知视图 + 红蓝叠图 + 数值残差摘要。
- **理由**：防止全流程长思考 + 无上限重试拖慢至单题 7~8 分钟。

## D8. 双层沙盒精细白名单 + Skill 前端 Vendored 集成 + 唯一坐标系真相源
- **结论**：
  - **AST 白名单**：允许 `import cadquery` / `import math` 及 `from math import ...`、循环变量 `_`、辅助函数与安全内置；严禁访问任何以 `_` 开头的 `ast.Attribute`、禁 `open`/`eval`/`exec`/`__import__`/`getattr` 等；Worker 执行前重定向 `sys.stdout` 防止 `print()` 污染 JSON 协议。
  - **前端集成**：将 `C:\Users\guff\.workbuddy\skills\mechanical-drawing-tutor` 的核心脚本与静态模板 vendored 拷贝至 `gongtu-v2/src/gongtu_v2/viewer/`，标注来源与校验版本。
  - **唯一坐标系**：统一采用与 Skill `cad_projection.py` 完全一致的国标第一角右手系（`+X` 右、`+Y` 后进纸面、`+Z` 上；三视图 `(u, v)` 均保持 `+u` 右、`+v` 上：`front=(x,z)`, `top=(x,y)`, `left=(-y,z)`），彻底消除俯视图纵轴极性反转与 HLR 背面遮挡隐患。

---

## 延后 / 待定事项（留待二期及以后）
1. **Web 交互层（FastAPI 上传页 + 历史管理）**：二期交付，一期专注离线 CLI 与考场闭环。
2. **真实手机拍照透视畸变矫正**：一期沿用质量门禁 + 去阴影（`ENABLE_DESKEW=0`）；二期收集实拍样本后再评估四点矫正。
3. **机件表达（剖视/断面/剖面线）与零件图（`eDOCr2` + 国标规则查表）**：三期交付，一期仅冻结接口协议。
4. **Ortho2CAD 去尺寸微调小模型**：二期视一期 18 题实测失败归因决定是否启动。
