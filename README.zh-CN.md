# CVI Lab · 碳毡多物理场增密实验室

[English](README.md) | **简体中文**

用于 C/C 复合材料碳毡化学气相渗透（CVI）的工艺研究工作台。可以建立装料与温压程序，用 Python/SciPy 有限体积法（FVM）计算增密过程，在 Three.js 中查看局部物理场，再用文献或独立炉次数据检验结果。**这是工程代理模型，不是已通过实炉精度认证的数字孪生。**

[快速启动](#快速启动) · [精度与限制](#定量可信度边界) · [独立盲测 GT 注册表 *(英文)*](docs/research/independent-gt-registry.md) · [后端 API](#后端-api-端点) · [测试](#自动化测试) · [标定与验证方法](docs/research/validation-and-calibration.md)

[后续研发任务书（Gemini 交接）](docs/research/gemini-handoff.md) · 包含冻结基线、复算命令、组分自适应收敛任务和分阶段验收标准。

| 使用方式 | 适合的任务 | 限制 |
|---|---|---|
| **在线 Python FVM（默认）** | 轴对称或三维耦合求解、时间表、场探针、扫描、标定、可信度与独立盲测研究 | 网格、边界和反应机理影响结果；需核查守恒和收敛诊断 |
| **离线单文件** | 无后端环境下演示装料、查看三维场和探索工艺趋势 | WebWorker 精简核，不等价于后端 Python FVM，不能运行固定验收、M2–M7 试算、交互式独立盲测或标定 |
| **OpenFOAM + Cantera 扩展** | 导出可运行的 OpenFOAM v2406 + Cantera 算例包、对接外部求解环境 | 执行需要外部 Linux/Docker/K8s 运行时；本文的定量精度数据不适用于该引擎 |

## 核心能力

- **分步耦合求解后端 (`backend/cvi_sim`)**：宏步更新准稳态气相输运、流动与温度，子步累积热解碳沉积量，孔隙结构演化反馈到后续宏步求解。
  - **流场 (`solver_flow.py`)**：2D 轴对称（`r-z`）或全三维交错网格（MAC FVM）求解变物性 Navier–Stokes–Brinkman + Boussinesq 自然对流，结合 Kozeny–Carman（或 Tomadakis–Robertson）渗透率演化。
  - **热场 (`solver_thermal.py`)**：全隐式 $2N\times 2N$ Newton 耦合求解能量方程与 P1 辐射传输方程，覆盖电阻加热管、感应耦合外热壁与 E-CVI 内热外冷反梯度。
  - **电磁场 (`solver_em.py`)**：复矢量磁位 Helmholtz 方程求解高频感应线圈涡流与趋肤效应；三维/轴对称直流电势 $\nabla\cdot(\sigma_{\mathrm{eff}}\nabla\varphi)=0$ 求解 E-CVI 电流密度与焦耳热。
  - **沉积与微结构 (`solver_species.py`, `materials.py`, `m6_propane_kinetics.py`, `m6_methane_kinetics.py`, `m7_dual_scale.py`, `m7_pah_kinetics.py`)**：内置甲烷模型分别输运 CH₄、C₂H₄、C₂H₂、PAH 和 H₂，另以被动碳示踪量核算含碳副产物。支持比表面积演化、分子与 Knudsen 扩散、可选双孔径近似和闭孔阈值 `0.06`（M4 增补逾渗一致闭孔）。旧版丙烷使用独立的简化路径；Phase M6 增补严格可选的第一性原理 C/H 守恒 CRECK 丙烷动力学（`m6-propane-pathway`，激活 C₂H₂）与高温低压等温 GRI-3.0 甲烷动力学（`m6-high-t-soot`，条件放开 `1450 °C` / `0.25 kPa` 窗口、碳守恒 LLJ+LH 炭黑气溶胶汇与可选 `wallReactionMode="graphite-wall"`）。Phase M7 进一步增补严格可选的 X 射线 CMT 锚定耦合双尺度纤维束微结构（`m7-dual-scale-tow`）与六组分重质 PAH 芘（`C₁₆H₁₀`）+ 纯 PAH 二聚炭黑动力学（`m7-high-t-pah-soot`，条件 `1450 °C` / `0.25 kPa` 窗口）。
- **三维可视化、双语交互与工程工具 (`src/scene.ts`, `src/workbench.ts`, `src/i18n.ts`)**
  - **全链路中英双语（前端 + 缓存无损后端）**：零外部依赖的顶栏 `EN / 中文` 切换按钮，支持 `?lang=en|zh-CN` URL 覆盖、浏览器语言自动识别（`localStorage` 记忆，默认回退英文）、运行中无损原地切换（不重建 WebGL 上下文）、离线单文件完整双语（`dist-offline/index.html`）、本地化 HTML/Word 工程报告，以及支持 `Accept-Language: en | zh-CN` 的缓存无损后端双语响应（输出 `Content-Language` 与 `Vary: Accept-Language`，默认 `"zh-CN"`，采用写时复制后置翻译，跨语言切换命中缓存 `< 1 ms`，并附带结构化告警码以实现前端 `0 ms` 即时重译）。
  - **8 个物理场视图**：密度、孔隙率、温度、压强、组分 / Thiele 模数、电磁、流场和沉积速率（沉积速率视图需要 Python FVM）。
  - **实时三维点探针**：悬停任意切片平面或碳毡表面即可读取三维坐标 $(x,y,z)$ 与多物理场局部数值；支持等轴/正视/俯视/侧视预设视角、`XY`/`ZY`/`XZ` 自由切片、剖切模式、气动羽流颗粒与热电偶探针显示。
  - **快速预设与多段工艺程序**：从甲烷电阻炉、高频感应热壁、直接通电 E-CVI、丙烷中心气道、三维料架侧向流或直立圆筒预设开始，支持分段升温、温压气氛切换、脉冲 P-CVI、上下翻转与表层去积碳。
  - **流式参数扫描、Pareto 寻优、热力学应力与 PLC 孪生回放**：SSE 实时推送可中止的耦合扫描任务、代理辅助多目标 Pareto 寻优、冷却热应力与翘曲单向力学分析，以及实炉 PLC CSV 数字孪生回放。
  - **工程报告与数据导出**：支持独立可打印双语 HTML 工程仿真报告（含 3D 截图、KPI、分层与探针表、M1–M7 溯源声明与定量双尺度 / 重质 PAH / 炭黑 / 壁面碳收支遥测）、可编辑 Word（`.docx`）导出、CSV 时序表、JSON 工况导入导出、高清 PNG 截图与全分辨率 ParaView VTU 导出。
- **直立圆筒工业件 3D 装填**：提供 `竖直圆筒` 布局和「直立圆筒工业炉 (全3D)」预设，可表示 Zhou 2024 类薄壁圆筒碳毡/保温筒，底部进气沿内孔与外环隙上升并向径向筒壁渗透；纤维半径 `fiberRadiusUm` 会同时改变比表面积、渗透率与有效扩散。
- **标定与独立盲测**：单参数反演 `kineticScale`，或正则化联合反演动力学、活化能、热解碳密度、氢抑制和轴向扩散参数；多炉次标定按炉次划分训练与盲测，集成强化的数据防泄漏/物理边界/组分收敛入库守卫（`POST /api/calibrate/multi`）与独立预检 CLI（`python -m backend.cvi_sim.intake_audit`），支持观测权重、分层密度误差和可辨识性检查。
- **可信度研究与交互式独立盲测**：查看四通道累计/瞬时碳收支（气相出口 + 碳毡沉积 + 壁面沉积 + 炭黑气溶胶）、流量不平衡、固体质量差、边界审计和能量方程残差；比较网格与时间步，或用拉丁超立方采样（LHS）估算增重和分层密度的分位数；并在「结果 → 可信度」内直接交互运行 6 组国际期刊 / 12 套冻结预设的独立盲测（支持 `仅甲烷` / `仅丙烷` 对称自动跳过、运行中止、JSON 导出与离线拒绝）。分位带反映输入假设，不代表实测预测区间；方程残差不是独立的整炉热量收支。
- **服务运行与云端部署 (`backend/app.py`, `backend/cvi_sim/runtime.py`)**：有界线程池并发限流、客户端断开/`AbortSignal` 协同取消、SHA-256 内容寻址线程安全 LRU 缓存、SSE 旁路选择性 GZip 压缩、`X-Request-ID` 链路日志与安全响应头、`/api/health`、`/api/metrics` 与 `/api/metrics/prometheus` 遥测接口，并支持可选的 Vercel + Google OAuth + Neon Postgres + Vercel Blob + Vercel Queues 生产部署（[部署指南](docs/deployment/vercel-and-production.md)）。

---

## 定量可信度边界

### 固定验收协议 `CVI-7/1`（M0 冻结基线）

在「结果 → 可信度」选择**名义模型**和 `standard` 网格，运行文献基准并导出 JSON。`CVI-7/1` 固定来自 3 篇文献的 7 个单件代理案例（`Benzinger 1999` ×3、`Tang 2018` ×1、`Li 2006` ×3）、`standard` 网格、4 个宏步、固定组分迭代、`legacy` 微结构/动力学、各向同性、`inletControlMode="flow"`、名义参数（`kineticScale=1.0`）、不拟合。Benzinger 三组和 Li 三组按增密端点计分，Tang 按瞬态曲线计分，末端不重复计入平均值。

| 指标 | 固定验收 `CVI-7/1` | 入口氢双位点试算 | 局部温氢饱和试算 | 工程目标 | 进阶目标 |
|---|---:|---:|---:|---:|---:|
| 七案例平均绝对增密误差 | 9.14% | 9.02% | 9.00% | ≤10% | ≤5% |
| 最大端点绝对增密误差 | 20.36% | 20.36% | 20.36% | ≤10% | ≤5% |
| Li 三组最大径向 RMSE（g/cm³） | 0.2852 | 0.0829 | 0.0468 | ≤0.10 | ≤0.05 |
| 最大累计碳收支差 / 入口碳量 | 0.547% | 0.547% | 0.243% | ≤1% | ≤0.1% |

**试算不替代固定验收，也不会输出固定协议通过徽章。** 选择试算模型后，展开 Li 案例查看 5/15 mm 的预测偏差与内外差。这 6 处数字化测点参与了模型开发：局部温氢模型的最大径向 RMSE 虽低于 `0.05 g/cm³`，但 4 kPa 下 15 mm 单点仍低估 `0.062 g/cm³`，不能证明完整径向分布准确。当前工况需在「求解 → 动力学标定、浮力与辐射」单独选择。详见[模型与对照结果](docs/research/validation-and-calibration.md#局部温氢饱和试算)。

### Li 2008 跨工况复核与五边界敏感性

上表 7 个单件代理案例仅来自 3 篇文献，径向指标仅用 Li 2006 的 6 个测点。在「可信度」勾选「加跑 Li 2008」，另算[英文期刊实验对照](docs/research/validation-and-calibration.md#英文期刊跨工况复核)：两种初始纤维体积分数（`7.1%` / `14.2%`）、`11` 个均密度读数、`28` 个切片读数。局部模型在标准网格 8 步下的 `30 / 90 h` 剖面 RMSE 为 **`0.1971 / 0.0844 g/cm³`**，未复现原来 `0.05 g/cm³` 的表现。结果单列，不参与拟合或固定评分，且同属卡尔斯鲁厄研究体系，不是独立实验室盲测。

加跑时可选择[五种边界对照](docs/research/validation-and-calibration.md#li-2008-轴向差与边界敏感性)，比较模型时建议统一组分迭代为 `8` 或 `16` 次（或使用 M1 自适应收敛）。在 `sealed-2mm` 等温封端对照中，保持流量和保持流速给出的 30 h 轴向差方向相反；不要把估读环隙当成实测工装尺寸，也不要仅凭方向正确判断定量精度。

### M1–M3 数值收敛、STP 一致性与可选微结构/动力学试验

- **M1 — 可选非线性自适应组分收敛**：设置 `speciesConvergenceMode="adaptive"`（`speciesRtol=1e-3`、`speciesMaxIterations=40`，推荐滞后欠松弛 `ω=0.7`）按宏步迭代求解非线性耦合组分至给定容差，输出逐宏步残差遥测与显式未收敛告警（`max_iterations`、`oscillating`、`diverging`、`non_finite`）。默认 `"fixed"` 模式在 `CVI-7/1` 上保持逐位不变（`MAX_ABS_DIFF = 0.0`：`9.1440% / 20.3579% / 0.2852 / 0.5468%`）。
- **M2 — 统一 STP 基准与入口边界一致性审计**：将全链条气体/流量换算统一到严格 STP 基准（`273.15 K`、`101.325 kPa`、`R = 8.314462618 J/(mol·K)`、`Vm = 22.41397 L/mol`），强制 `inletControlMode` 互斥（`"flow"` SLM 与 `"velocity"` m/s 互斥，并显式指定温度与面积基准），通过 `boundaryAudit` 报告名义与开放网格面积、遮挡状态、`T_in` 与 `T_set`、`u_in` 与 `u_hot`、离散与解析质量/碳通量偏差以及出口切向流占比。
- **M3 — 可选微结构与动力学试验**（仅限 Python FVM 双向耦合内置甲烷机理，不计入 `CVI-7/1` 固定验收）：
  - `microstructureModel`：`ts-bosanquet`（Tomadakis–Sotirchos 双曲折度 + Tomadakis–Robertson 渗透率 + `fiberOrientation` 各向异性张量：`isotropic`、`planar-xy`、`axial-y`、`cylindrical-radial`）及试验性 `rikvold-stell-ts`。
  - `kineticsModel`：`m3-lh-saturated`（一级 Langmuir–Hinshelwood 饱和）与 `m3-lh-pathway`（二级路径动力学，在 `A0` 与三维排布上被动副产物为 `0.0000 g`）。
  - 在 `sealed-2mm A0`（8 宏步、M1 自适应 `ω=0.7`）上的复算结果：`M3-J1-rad`（`ts-bosanquet + m3-lh-saturated + cylindrical-radial`）将 `14.2%` RMSE 从 `0.1508` 降至 `0.0558 g/cm³`，`p90` 从 `0.1218` 降至 `0.0678 g/cm³`；`M3-J2-rad`（`ts-bosanquet + m3-lh-pathway + cylindrical-radial`）达到 `14.2%` RMSE `0.0414 g/cm³`（`p90` `0.0726`，副产物 `0.0000 g`）。
  - **诚实权衡**：两者在 `A0 7.1%` 上较名义模型退化（`0.0822 → 0.1287 / 0.1432 g/cm³`），未叠加 M4-P3 时 `CVI-7/1` 平均增密误差为 `10.17% / 11.52%`（`Tang` 偏差 `+5.9% / +8.3%`）；试验性 `rikvold-stell-ts` 在旧版冻结出口记账下的 4 步三维 `tube` 曾出现 `1.147%` 累计碳差（已由下文 M4-A 解决）。

### M4 升级：三维网格离散与高保真可选物理

所有 M4 物理开关均为**严格可选**（不计入 `CVI-7/1` 固定验收；默认 `CVI-7/1` 保持逐位不变）：

- **M4-A — 三维热边界、镜像对称性、圆筒亚格子与子步碳守恒**：
  - 默认 7 排布 × 3 档网格的碳毡体积误差保持 `≤ 0.12%`（最差 `-0.1169%`）；支撑柱等距并列回退修复恢复了 `rack fine` 精确 `x` 轴镜像对称性（`mirrorMaxAbsRhoX: 0.0107 → 0.0000 g/cm³`），主占比体素层归属消除了薄间隙（`gap < dy`）丢层缺陷。
  - 可选 `thermalBoundaryMode="danckwerts-pid"` 将三维入口 `300 K` 狄利克雷辐射黑洞（此前泄露 `4.9–8.3 kW`，为物理对流焓的 `8.4–14.3×`）替换为 Danckwerts 对流焓入口，限制不透明/气腔界面导热仅使用 `k_base` 并按真实发热管面积缩放，加入热区设定点 PID（同时支持单区与三区温控曲线），并对齐 `tube` 薄壁亚格子阈值（`wall < dx`，将 `tube` `fine → ultra36` 跃迁从 `+3.37–4.18%` 降至 `+1.22–1.34%`）。在三维 `rack`/`staggered` 上，`standard → fine` 增重偏移与最大同层密度差从 **`+2.7–5.5%` / `0.034–0.045 g/cm³`** 压降至 **`-1.12%..+0.38%` / `0.0061–0.0103 g/cm³`**（`stack`：`+0.21% / 0.0047`，`channel`：`-1.43% / 0.0069`，`tube`：`+0.24–0.58% / 0.0014–0.0023`）。
  - 可选 `substepConservationMode`（`"reconcile-outlet"` / `"pfr-damped"`）将子步固体摄碳增量与出口碳通量协调对账，同时完整保留瞬时组分 PDE 残差（`-0.0143 g`，绝不掩盖 PDE 守恒缺陷），将 4 步三维 `tube` `rikvold-stell-ts` 累计碳差从 **`1.147% → 0.00007%`**（使用 `"pfr-damped"` 还可将 4 步相对 16 步的时间截断误差从 `+2.24%` 降至 `+1.57%`）。
  - **笛卡尔网格诚实边界**：小于单网格尺寸的料块间水平气道（`rack 18.8 mm`、`staggered 16.6 mm`、`annular 13.3 mm`）及 `7.2 mm` 托盘仍低于 `fine`（`21.4 mm`）体素分辨率，分辨此类微通道需使用 OpenFOAM 或贴体网格。
- **M4-P2 — 逾渗一致闭孔（`rikvold-stell-ts`）**：将反应比表面积 $S_v$ 与多孔区 CH₄ 活化闭孔阈值统一至 $\varepsilon_{\text{close}} = \max(0.06, \min \varepsilon_p)$ 并引入 Hermite 平滑过渡带（`band = 0.04`），消除 `[0.06, 0.11]` 区间内输运截断而反应继续的失配。使 `rikvold-stell-ts` 的 `A0 p90` RMSE 降低 **51–54%**（`0.1395 → 0.0644` / `0.1235 → 0.0601 g/cm³`），`A0 14.2%` 降低 **21–24%**（`0.1437 → 0.1132` / `0.1078 → 0.0824`），`CVI-7/1` 平均增密误差由 **`14.68% → 11.28%`**（`Li 0/4 kPa`：`0.071/0.149 → 0.027/0.057`）。该闭孔严格限定于 `rikvold-stell-ts`，避免与 `ts-bosanquet + M4-P3` 叠加时重复截断上限密度。
- **M4-P3 — 可选织构–密度耦合（`textureDensityModel="zhang2002-h2-ch4"`）**：在启用 `textureDensityCoupling=True` 时，以局部 $p_{\text{H}_2}/p_{\text{CH}_4}$ 与 $p_{\text{H}_2}$ 协同化学吸附律替换旧版提前塌缩的 `c4/(c2+c5+c3)` 比值。将 `CVI-7/1` `M3-J1-rad` 平均增密误差从 **`10.17% → 6.11%`**、`Li 0 kPa` 径向 RMSE 从 **`0.075 → 0.003 g/cm³`**（`Li 4 kPa`：`0.118 → 0.057`，`Li 10 kPa`：`0.268 → 0.144`）；同时改进 `legacy`（`wR 0.297 → 0.112`，`meanGain 9.26% → 7.28%`）与 `M3-J2-rad`（`meanGain 11.52% → 8.96%`，`wR 0.228 → 0.126`），并在三维 `rack`/`tube` 中保持粗糙层状 `ρ_PyC ≈ 2.06–2.09 g/cm³`。**明确适用温压域**：仅在甲烷 ICVI **`~1050–1120 °C、15–35 kPa`** 范围内验证有效，不适用于高温低压真空工况（`1200 °C、1.33 kPa` 下 Jeong 2019 实测 HT/LT 织构顺序反转）。
- **M4-P1 — 可选试验性化学摩尔膨胀 / Stefan 流（`molarExpansionFlow: bool = False`）**：在流动连续性方程中引入经 Darcy–逾渗门控 `(k_eff/(k_eff+1e-10)) * smoothstep(eps, eps_close+0.01, 0.04)` 约束的化学摩尔净生成源并采用阻尼流–组分外 Picard 耦合。将 `c_sum / c_ideal` 从 `1.24–1.26 → 0.996–1.015`（二维）和 `1.09–1.15 → 1.02–1.07`（三维），同时保持严格 FVM 碳守恒（二维瞬时碳差 `~1e-12%`，三维 `< 2e-4%`），并改善 M3 模型在 `CVI-7/1` 上的表现（`M3-J1-rad` `meanGain 10.17% → 8.84%`，`M3-J2-rad` `wR 0.228 → 0.173`）。**诚实权衡**：约 25% 的 Stefan 停留时间缩短导致 `A0 7.1%` RMSE 退化（`0.1287 → 0.1715` / `0.1432 → 0.2019`）、`legacy` `CVI-7/1` 升至 `12.02%`，且求解耗时增加约 `3.5×`。

### M5 升级：独立盲测 GT 验证集（6 集 / 45 工况 / 125 空间读数）、后端双语与实炉入库审计

- **6 组国际期刊独立盲测验证集（`split="blind"`，只读、冻结参数、零拟合、`scorecard=None`）**：通过 `GET /api/validation/blind-catalog`、`POST /api/validation/blind` 及「结果 → 可信度」中的交互式**运行冻结参数盲测**面板调用（支持动态勾选 6 组数据集与 12 套冻结预设、仅甲烷/仅丙烷预设遇异种前驱体对称自动跳过、运行中**中止**、JSON 导出与 `dist-offline/index.html` 显式离线拒绝），与 `CVI-7/1` 评分和任何标定闭环严格隔离；完整 §5 元数据卡、原始真值表、Phase M6–M7 盲测复核与 21 条排除候选清单见[独立盲测 GT 注册表 *(英文)*](docs/research/independent-gt-registry.md)。
  - **累计已验证覆盖**：**6 组数据集 / 45 个可复现工况**（跨 5 家独立实验室共 `35` 个严格独立实验室工况；剔除陶瓷与泡沫压力测试后 `33` 个）/ **125 个空间读数**（`80` 个纤维预制体内部读数 + `45` 个环形壁面轴向读数）/ 跨 2 家独立实验室的 **15 个丙烷（`C₃H₈`）工况**。
  - **诚实缺口账本（对标 `gemini-handoff.md` §5）**：可复现盲测工况 `≥ 30`（**已达标：45**）、空间读数 `≥ 100`（**已达标：125**）、丙烷盲测覆盖（**已补齐：0 → 15**）；**多层完整工业炉次（`0 / 3`）**、**大筒实测工况（`0 / 3`）**与**独立工业盲测炉次（`0 / 10`）**仍为**未闭环缺口**，需通过真实合作实炉数据入库补齐。

| 盲测数据集（`sourceId`） | 独立实验来源、气氛与尺度 | 冻结模型主要表现（M1 自适应，零拟合） | 诚实差距 / 失效边界 |
|---|---|---|---|
| `jeong2019-kicet` *(M4)* | Jeong et al., *J. Korean Ceram. Soc.* 2019（`10.4191/kcers.2019.56.3.09`，韩国 KICET）· 2 工况 / 6 空间点 · `CH₄/H₂`、2.5D PAN 碳毡（`1200 °C、1.333 kPa`） | `P100`（`179.7 nm/h`）：`m3-lh-saturated` **`141.9 nm/h (-21.0%)`**、`m3-lh-pathway` **`138.3 nm/h (-23.0%)`**，大幅优于 `legacy` `63.5 nm/h (-64.7%)`；`P100/P5` 比值改善约 55×（`109–114×` 对比 `6,346×`；实测 `10.0×`） | 极端低压 `95% H₂`（`P5`）仍低估约 14×（`1.27 vs. 18.0 nm/h`，`-92.9%`）；实测 HT/LT 织构反转限定 Zhang 2002 仅适用于 `~1050–1120 °C、15–35 kPa` |
| `nam2020-vast` *(M4)* | Nam et al., *Chem. Eng. Trans.* 2020（`10.3303/CET2078036`，越南河内 VAST）· 9 工况 · `CH₄:H₂=1:2`（`6.6–93.3 kPa`、`1000–1150 °C`、`10 h`） | `m3-lh-pathway` 取得最低 9 组综合 RMSE（**`0.0440 g/cm³`**，MAE `0.0352`，`legacy` 为 `0.0462`/`0.0430`），开孔窗口（`6.6–30 kPa、1100 °C`）`Δρ` MAPE 由 **`66.8% → 29.6%`**（RMSE `0.0461 → 0.0249 g/cm³`） | 在 `≥60 kPa` 或 `1150 °C` 下，实测层间狭缝孔口封闭导致 `ε_open` 停滞在 `~8.2–8.8%`，而碳毡求解器继续填充至 `EPS_CLOSED = 6.0%`（过估 `+55%..+91%`） |
| `benzinger1998-1999-part23` *(M4)* | Benzinger & Hüttinger Parts II & III（*Carbon* 36/37，`10.1016/S0008-6223(97)00238-8` & `239-X`；Akhare et al. 2024 数字化）· 10 工况（69 点）· `CH₄/Ar`、烧结多孔 $\alpha\text{-Al}_2\text{O}_3$ | **跨基体陶瓷域边界压力测试**（与 `CVI-7/1` Part V 碳毡同属卡尔斯鲁厄课题组，非碳毡基体；不计入 35 个独立实验室工况） | 4 个碳毡模型全部系统性过估（平均末端误差 `+85.7%..+101.4%`，瞬态 RMSE `0.104–0.124`）：烧结氧化铝在 `ε_res ≈ 12.7%` 即封孔（碳毡默认 `6.0%`），且碳毡 $S_v$ 高出陶瓷毛细孔 $4\varepsilon/d_p$ 约 3.4 倍 |
| `vignoles2012-lcts-propane` *(M5)* | Vignoles et al., *Ceram. Eng. Sci. Proc.* 33(8) 2012（`10.1002/9781118217528.ch16`，法国 CNRS/LCTS 波尔多）· 7 工况（5 块 2.5D 预制体 + 2 块泡沫）/ 10 纤维空间点 · 纯 `C₃H₈`（`950–1050 °C`、`0.5–5 kPa`） | 首个独立实验室丙烷盲测集（`digitizedFlag=false`）；全部 37 组名义与敏感性算例无失步收敛（`failedSteps=0`，`cumC ≤ 0.41%`） | 暴露内置丙烷氢化学计量缺陷（`C₃H₈ → 1.5 C₂H₄ + 2.5 H₂`、缺失 `C₂H₂`），导致 `950 °C` 泡沫低估 `-88.1%..-88.8%`（`2.9–4.3 vs. 25–37 μm`）且梯度近零；单尺度碳毡闭孔上限 `δ_max = 4.50 μm` 低于实测 `12–13 μm` 束间涂层 |
| `park1994-krict-propane` *(M5)* | Park et al., *Korean J. Mater. Res.* 4(3) 1994（`KoreaScience:JAKO199411920332295`，韩国 KRICT/KAIST/ADD）· 8 组 $L_8$ 工况 / 64 个 2 mm 切片空间点 · `C₃H₈/N₂`（`900/1100 °C`、`5/50 Torr`、`100 h`） | `propane-ts-bosanquet`（`RMSE 0.1373`）较 `legacy`（`0.1800`）降误 24%；M4 `reconcile-outlet` 将低流量 `No. 6` 累计碳差由 **`4.4626% → 2.92e-10%`**（`failedSteps=0`，保持 `ρ=1.5339`） | 各模型普遍过估体增密（`+0.02..+0.33 g/cm³`）、倒置 `No. 5` 与 `No. 1` 排序并高估 `1100 °C` 表芯差（`+0.20..+0.27` vs. `+0.042..+0.054 g/cm³`）；同时定位并修复 3D 无加热体电阻排布收敛问题（`SOLVER_3D_RESISTANCE_NO_HEATER`） |
| `sohda1997-tanso-methane` *(M5)* | Sohda & Diefendorf, *TANSO* 1997（`10.7209/tanso.1997.153`，日本石油 / 美国克莱姆森大学）· 9 工况（6 条轴向剖面 = 45 空间点 + 3 组黏胶碳毡）+ 4 质谱检查点 · 纯 `CH₄`（`1100–1400 °C`、`2–50 Torr`） | `1300 °C` 黏胶碳毡中，冻结 M3 由 `legacy` `0.474 (-66.2%)` 跃升至 **`0.989–1.144 g/cm³ (-22.0%..-8.7%)`**（$r_f=3.5\text{ }\mu\text{m}$ 达 `1.236 g/cm³`、`-0.8%`，实测 `1.245`）；`50 Torr` 壁面峰值提升 `32×`（`5.75` vs. `0.18 μm/h`） | 5 个模型均低估 `1100 °C`（`-83%..-96.5%`），M3 因缺焦油/炭黑汇在 `1400 °C`（`OOW`）过冲 `+44.6%..+68.3%`，且 `1250 °C / 6 kPa` 查表截断与无非多孔石墨壁面引发使质谱 `CH₄` 转化率仅 `2–7%`（实测 `50–90%`） |

- **缓存无损后端双语本地化（`Accept-Language: en | zh-CN`）**：所有 `/api/*` JSON 载荷、SSE 进度/错误事件及 HTTP 400/401/403/404/422/429/500 错误均按 `Accept-Language` 协商语言（返回 `Content-Language` 与 `Vary: Accept-Language`，支持顶层请求 `locale` 覆盖，默认 `"zh-CN"` 以 100% 向后兼容既有测试与客户端）。纯写时复制（Copy-on-Write）后置本地化（`backend/cvi_sim/i18n_backend.py`）不修改 `make_cache_key()`、不原地改写缓存字典（切换 `en` / `zh-CN` 命中 LRU 缓存 `< 1 ms`），保持 `sensors[].label`/`id` 规范不变以保护前端状态，并追加结构化告警码（`warningEntries`、`windowIssueEntries`、`solverWarningEntries`）支持前端 `0 ms` 即时重译。
- **强化工业多炉次盲测入库审计（`POST /api/calibrate/multi` 与 `intake_audit` CLI）**：校验大小写与空白不敏感的 `runId` 唯一性、跨训练/留出集的 `specimenIds`/`batchId`/指纹防泄漏、`finalLayerDensities` 物理上下界与前置层数核验、跨划分气氛/模型一致性、快速代理多孔体积护栏，以及以组分收敛和碳守恒门控 `usable` 与 `ci95`。提交前可运行独立 CLI `python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json [--strict]` 预检原始 JSON。

### M6 升级：第一性原理丙烷动力学、高温低压甲烷炭黑气溶胶与几何石墨壁面反应

所有 M6 物理扩展均为**严格可选**，全部源自一级反应机理与独立同行评审文献，**零盲测集拟合**且**零运行时 Cantera 依赖**（静态内嵌 NumPy 速率表），不计入 `CVI-7/1` 固定验收（`CVI-7/1` `legacy`、旧版丙烷、`m3-lh-saturated` 与 `m3-lh-pathway` 保持逐位不变，`MAX_ABS_DIFF = 0.0`）。完整 M6 冻结盲测复核表见[独立盲测 GT 注册表 *(英文)*](docs/research/independent-gt-registry.md)。

- **M6-A — 第一性原理 C/H 守恒丙烷路径（`kineticsModel="m6-propane-pathway"`，仅限 `gas="propane"`，[m6_propane_kinetics.py](backend/cvi_sim/m6_propane_kinetics.py)）**：
  - 将旧版 4 组分丙烷路径替换为严格 5 组分（`C₃H₈、C₂H₄、C₆H₆、H₂、C₂H₂`）网络并恢复活性 `C₂H₂` 通道，气相速率取自 Cantera 3.1.0 **CRECK C1–C3 HT**（Serse et al. 2023，`10.1016/j.cartre.2023.100263`），包含并联炔丙基/C4 直接芳构化、扩展低至 `0.45 kPa` 的 Norinaga `C₂H₂` 环化以及与 M3 统一的竞争 Langmuir–Hinshelwood 表面化学（`k_s1 = 0`）。解析化学计量误差严格为零（`max |Eν| = 0`），将反应器 H 原子不平衡由 **`0.37–23.4% → ≤ 1.36e-8%`**（二维；Vignoles `≤ 6.29e-10%`）/ **`≤ 7.14e-5%`**（三维），全 2D/3D 工况 `0` 失步且 M4-P1 Stefan 摩尔膨胀闭合良好（`cSum/cId = 0.968–0.984`）。
  - **冻结盲测复核**：在 `vignoles2012-lcts-propane` 上，5 块 2.5D 预制体边缘厚度 MAPE（`δ_cyl`）由 **`65.94% → 39.45%`**（`ts`）/ **`39.05%`**（`rikvold`），边–芯正梯度符号由 **`3/5 → 5/5`**，`950 °C` 60-ppi 泡沫 `F1/F2` 由 `2.89/4.13 → 7.54/13.75 μm`（`ts`，`F2` 提升 `3.3×`）与 `8.09/15.57 μm`（`rikvold`，`F2` 提升 `3.8×`，泡沫 MAPE **`88.64% → 62.78%`**）；在 `park1994-krict-propane` 上，8 组 Spearman 秩相关 $r$ 由 **`0.5422 → 0.6747`**，`rikvold` 密度 RMSE 由 **`0.1378 → 0.1277 g/cm³`**（`ts` `0.1373 → 0.1454`），`No. 6` 启用 `reconcile-outlet` 后 `cumC = 1.44e-10%`、`H_imb = 6.77e-9%`。
  - **诚实遗留非动力学差距**：单尺度碳毡圆柱闭孔上限 `4.50 μm` 仍无法表示双峰 2.5D 预制体 `12–13 μm` 束间涂层（开孔芯部扩散推高芯部 MAPE）；Park 碳化酚醛布实际反应 $S_v$ 远低于随机纤维毡代理；`950 °C` 泡沫速率仍高于甲烷标定 Li `k_s3`；5 组分集总将全机理中约 `19–24%` 慢速 `CH₄` 碳并入活性 `C₂`。
- **M6-B — 高温低压甲烷动力学、炭黑气溶胶汇与几何热石墨壁面（`kineticsModel="m6-high-t-soot"`，仅限 `gas="methane"`；`wallReactionMode="off" | "graphite-wall"`，[m6_methane_kinetics.py](backend/cvi_sim/m6_methane_kinetics.py)）**：
  - **条件高温低压窗口**：仅当 `kineticsModel == "m6-high-t-soot"` 时放开 `800–1450 °C` 与 `0.25–100 kPa`（其他模型仍维持 `800–1300 °C`、`1.0–100 kPa`），并输出结构化窗口码 `WINDOW_M6_HIGH_T_SOOT`、`WINDOW_M6_GRAPHITE_WALL`、`WINDOW_HIGH_T_ABOVE_1300C`（M6-A 对应 `WINDOW_M6_PROPANE_PATHWAY`）。
  - **第一性原理闭合与四通道碳审计**：内嵌等温 Cantera GRI-3.0 二维/三维速率表（`800–1450 °C`、`0.25–100 kPa`，修复旧版绝热自冷 `158 K` 缺陷）、扩展 Norinaga 芳构化（`1450 °C`、`0.15 kPa`）、CRECK 活性位饱和与 Hertz–Knudsen 碰撞上限、原样 Leung–Lindstedt–Jones（`1991`，`10.1016/0010-2180(91)90114-Q`）炭黑成核/凝并/表面生长（叠加热解 LH 氢抑制与 `C₆H₆` 凝结）以及网格无关几何热石墨壁面反应（平滑壁极限 `v_wall_act = k_max_eff / S_sat`，精确二维壁面积与三维 $\pi/4$ 圆柱投影）。实现严格瞬时**四通道组分碳守恒**（`C_in = C_out_gas + C_dep_felt + C_dep_wall + C_soot_aerosol`），不平衡度 **`< 3.5e-11%`**（二维）/ **`< 2.9e-4%`**（三维），并在 `carbonBalance`、`numericalAudit`、`sootRisk` 与工程报告中输出 `sootCarbonLossPct`、`sootYieldPct`、`sootFluxMolS`、`sootAerosolG`、`wallDepositionPct`、`wallFluxMolS`、`wallDepositedG`、`peakSootAreaMInv`。
  - **冻结盲测复核与零失真交叉检验（`wall="graphite-wall"`）**：在 `sohda1997-tanso-methane` 上，3A 45 点轴向壁面 RMSE 由 **`3.860 → 2.431 μm/h`**（`-37.0%`；`wall="off"` 为 `3.106 μm/h`、`-19.5%`；`T1400-P20Torr` 由 **`4.941 → 0.874 μm/h`**，改善 `5.7×`），3B 黏胶碳毡准确捕捉 **`1300 → 1400 °C` 炭黑夺碳翻转**（`0.1908 / 0.8795 / 0.7898 g/cm³`，累计炭黑占碳 `0.0% / 36.6% / 72.6%`，三温 RMSE `0.5849 → 0.5623`），3C 质谱 `CH₄` 转化率由 `2–7% → 65–86%`（`0.350 → 0.142`，实测 `0.420 → 0.096`）并呈现 `C₂H₂` 峰后衰减。交叉核验确认 `nam2020-vast` 同步改善（`wall="off" / "graphite-wall"` 下 RMSE `0.0440 → 0.0435 / 0.0431 g/cm³`，开孔 MAPE `29.58% → 25.40% / 27.94%`），`CVI-7/1` `legacy` 逐位不变（`0.0`），`m6-high-t-soot` 在 `Benzinger I–III` / `Li 2006` 上与 `m3-lh-pathway` 偏差在 `0.00–0.80%`（`wall="off"`，`sootMax ≤ 0.13%`）/ `0.00–1.35%`（`wall="graphite-wall"`，`sootMax ≤ 0.15%`）内（三维 `Tang 2018` 为 `-1.4%..-2.0%`），`jeong2019-kicet` `P100` 偏移（`138.35 → 96.8` `wall="off"` / `100.7 nm/h` `wall="graphite-wall"`）已透明分解为 `-18.2`（去除 `< 6 kPa` 截断偏置）+ `-23.3`（`5.8%` 炭黑初生），壁面反应回补 `+3.9 nm/h`。
  - **诚实遗留差距**：Sohda `2–10 Torr` 与 `1100 °C` 黏胶毡仍偏低（未建模上游预热段、黏胶纤维高粗糙度与低压自由基壁面粘附），3C 长停留时间（`τ = 0.43 s`）下 5 组分单芳烃代理导致 `C₆H₆` 平台偏高，且三项工业 GT 公开缺口（多层炉 `0 / 3`、大筒 `0 / 3`、独立工业盲测 `0 / 10`）**保持不变**。
- **8 套冻结盲测预设与对称前驱体自动跳过**：在原有 5 套（`legacy`、`ts-bosanquet`、`rikvold-stell-ts`、`m3-lh-saturated`、`m3-lh-pathway`）基础上新增 `m6-propane-pathway`（`仅丙烷`）、`m6-high-t-soot`（`仅甲烷`）与 `m6-high-t-soot-wall`（`仅甲烷`），后端接口与前端可信度面板均支持 `PRESET_METHANE_ONLY`（`仅甲烷`）与 `PRESET_PROPANE_ONLY`（`仅丙烷`）对称自动跳过。

### M7 升级：耦合双尺度纤维束微结构与六组分重质 PAH 炭黑动力学

所有 M7 物理扩展均为**严格可选**，全部源自一级同步辐射 CMT / 反应机理与独立同行评审文献，**零盲测集拟合**且**零运行时 Cantera 依赖**（静态内嵌 NumPy 表），不计入 `CVI-7/1` 固定验收（`CVI-7/1` `legacy`、`ts-bosanquet`、`rikvold-stell-ts`、`m3-*` 与 `m6-*` 保持逐位不变，`MAX_ABS_DIFF = 0.0`）。完整 M7 冻结盲测复核表见[独立盲测 GT 注册表 *(英文)*](docs/research/independent-gt-registry.md)。

- **M7-A — 耦合双尺度纤维束 + 束间大孔微结构（`microstructureModel="m7-dual-scale-tow"`，[m7_dual_scale.py](backend/cvi_sim/m7_dual_scale.py)）**：
  - **同步辐射 X 射线 CMT 锚定与严格双孔隙守恒**：规范变体 `D3_cmt_cc2_ec06` 严格冻结 Coindreau & Vignoles（*J. Mater. Res.* 2005 Fig. 9，`10.1557/JMR.2005.0311`）常数（`φ_f,tow = 0.58`、`L_tow = 150 μm`、`R_bundle,ref = 14.90 μm`），复现 CC0/CC1/CC2 阶段 `S_v = 145.7k / 89.9k / 29.1k` 对比实测 `146k / 102k / 31k m⁻¹`（`-0.2% / -11.9% / -6.0%`），耦合 Vignoles et al.（2007）Table I 纱束曲折度、Rikvold–Stell 束内 `S_v`、逐组分 Thiele 有效因子 `η_tow,i` 与方向性 Tomadakis–Sotirchos 大孔输运（与 `couplingMode="two-scale"` 互斥）。全 2D/3D 保持严格守恒（`solidInventoryDefectG ≤ 1.4e-14 g`、`|ε - (ε_micro + ε_macro)| ≤ 1e-15`、`failedSteps = 0`），并输出增量 `diagnostics.dualScale` 遥测与 `WINDOW_M7_DUAL_SCALE_TOW` 窗口码。
  - **冻结盲测复核**：在 `vignoles2012-lcts-propane`（配对 M6-A）上打破 `4.5 μm` 单尺度闭孔上限（`δ_macro = 12.8–23.8 μm`、`clMic = 1.00`），取得 **`5/5` 正向 B > C 梯度**（`GradMAE = 3.33 μm`；`δ_cyl` 边/芯 MAPE `45.67% / 87.16%`；泡沫 `87.5%`、零发散）；在 `park1994-krict-propane`（配对 M6-A）上将 64 切片 `Δρ_S-C` RMSE 降低 **`-38%`**（`0.1623 → 0.1000 g/cm³`）并恢复三维加热方箱 **`No. 5 > No. 1`**（`1.768 > 1.747`），同时透明报告二维体密度 RMSE `0.2083`（`Spearman 0.6747`）及树脂炭碳布层合敏感性（`D1b`：`Spearman 0.9398`、`Δρ_S-C 0.0392`）。交叉核验显示 `nam2020-vast`（`m3`：`0.0454` RMSE）、`jeong2019-kicet`（`m3`：`P100 140.6 / 141.8 nm/h`）与 `CVI-7/1` `Benzinger I–III`（`+6.5%..+14.1%`，优于 `ts-bosanquet`）。
  - **诚实适用边界**：面向 **2.5D/3D 编织/针刺纤维束预制体与碳布层合体**；无束随机碳毡（`CVI-7/1` `Tang / Li` `-22%..-52%`）应继续使用 `ts-bosanquet` / `rikvold-stell-ts`，Nam 沥青微裂纹基体开孔 MAPE 仍为 `82.25%`，Vignoles 在 M6-A 下的 `950 °C` 泡沫低估与 `1050 °C` `δ_macro` 过冲源于丙烷重质 PAH 成熟动力学而非微结构缺陷。
- **M7-B — 六组分重质 PAH（`C₁₆H₁₀`）+ 纯 PAH 二聚炭黑动力学（`kineticsModel="m7-high-t-pah-soot"`，仅限 `gas="methane"`，[m7_pah_kinetics.py](backend/cvi_sim/m7_pah_kinetics.py)）**：
  - **第六气相组分（`c6 = A4` 芘）与严格无环 DAG**：引入芘（`C₁₆H₁₀`）并内嵌静态 CRECK `CVICVD_2210` + GRI-3.0 + Norinaga + ABF 2000 + LLJ 1991 + Li 2007/2008 速率表（零运行时 Cantera），15 步反应解析化学计量严格为零（`max |Eν| = 0.0`，C 与 H 双守恒），采用纯 PAH 二聚炭黑成核（`2 C₁₆H₁₀ → 32 C_soot + 10 H₂`）与无环 M 矩阵 DAG（`failedSteps = 0`，二维 C/H 不平衡 `≤ 5.95e-11%`、三维 `≤ 2.06e-5%`，网格无关 `peakWallUmH = 3.454 / 3.396 / 3.413 μm/h`）。与 M6-B 共享条件 `800–1450 °C` / `0.25–100 kPa` 甲烷窗口，输出 `WINDOW_M7_HIGH_T_PAH_SOOT` 及增量 `outletPahPpm` / `peakPahMolM3` / `pahFluxMolS` / `pahCarbonFluxMolS` 遥测，并可与 `m7-dual-scale-tow` 无缝组合。
  - **冻结盲测复核与交叉核验**：在 `sohda1997-tanso-methane`（`graphite-wall`）上将 3A 45 点 RMSE 降至 **`2.013 μm/h`**（MAE `1.577`，**较 M6-B `2.431` 降 `-17.2%`**，较 M5 `3.860` 降 `-47.8%`；`1300/50T` RMSE `3.11 → 1.20 μm/h`），保持 3B `1300 → 1400 °C` 翻转（`0.191 → 0.871 → 0.628 g/cm³`），3C `τ = 0.12 s` 精确命中 `X_C6H6 = 5.32e-4`（实测 `5.30e-4`，误差 `0.4%`），`τ = 0.43 s` 将 **`X_C6H6` 压降至 `8.23e-4`（较 M6-B `2.40e-3` 降 `2.92×`）**、**`C₆H₆/C₂H₂` 压降至 `0.0243`（较 M6-B `0.0689` 降 `2.84×`）**，与完整 452 组分 Cantera CRECK `CVICVD_2210`（`7.49e-4`）一致。交叉核验确认 **Nam 2020** 优于 M6-B 与 M3（`All-9 RMSE 0.0401`、`wall: 0.0394`、`Open MAPE 24.52%`、`maxCImb 0.115%`），**Jeong 2019** 小幅改善（`98.38 / 104.69 nm/h`），`CVI-7/1` `legacy` 逐位不变（`0.0`）且 `m7-high-t-pah-soot` 为 `10.53%`（`0.0%` 炭黑，三维 `Tang 2018` `4.37% → 3.57%`）。
  - **诚实遗留差距**：Sohda 3C `τ = 0.43 s` 等温气相苯下限（仍高出质谱 `3.0e-6` 约 `270×`，已由完整 452 组分 CRECK 证实，可能源于下游采样管路冷凝）、Sohda 3A `1400 °C` 峰值过冲（`10.14` vs. `6.38 μm/h`，且需配合 `graphite-wall`）、Sohda 3B `1100 °C` 碳毡偏低（`0.191`）、仅限甲烷气氛，以及三项工业 GT 公开缺口（`0 / 3`、`0 / 3`、`0 / 10`）**保持不变**。
- **12 套冻结盲测预设**：在原有 8 套 M0–M6 预设基础上新增 `m7-dual-scale-propane`（`仅丙烷`）、`m7-dual-scale-methane`（`仅甲烷`）、`m7-high-t-pah-soot`（`仅甲烷`）与 `m7-high-t-pah-soot-wall`（`仅甲烷`），后端接口与前端可信度面板继续保持 `PRESET_METHANE_ONLY` / `PRESET_PROPANE_ONLY` 对称自动跳过。

### 三维排布覆盖与实炉标定工作流

七种内置排布另有[三维数值复核与补充实验来源](docs/research/validation-and-calibration.md#排布复核与外部实验记录)。运行 `python -m examples.layout_audit --grid standard --model local` 检查分层、守恒和装料体积。默认装料三档网格的最大体积偏差已控制在 `0.12%` 以内；这不代表密度场已网格无关，单件的分段取样也不能验证多件叠放。

使用实炉数据时，先还原装料和工况，在「标定 → 多炉次标定与独立盲测」下载[合成模板](examples/furnace-campaign.synthetic.json)（`schemaVersion: "cvi-campaign-v1"`），替换为实际测量值并按炉次划分 `trainingRuns` 与 `holdoutRuns`（将流量计读数换算至 STP `273.15 K / 101.325 kPa` 并设 `isSynthetic: false`），先在本地执行 `python -m backend.cvi_sim.intake_audit <campaign.json> --strict` 通过严格预检，再提交查看两组误差、95% 置信区间（`ci95`）与 `intakeAudit` 审计状态，不会自动覆盖当前工况。**仓库不含独立工业炉精度认证数据。**

---

## 快速启动

### 1. 本地开发 / 单源部署（推荐）

建议 **Node.js 22+**（Node.js 22.6+ 支持内置 TypeScript 测试执行）和 **Python 3.12**，在仓库根目录执行：

```bash
# 安装依赖并构建静态前端
npm ci
npm run build

# 安装后端依赖并启动单源 FastAPI 服务
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

打开 `http://localhost:8000/` 即可使用完整前后端多物理场工作台（可附加 `?lang=en` 或 `?lang=zh-CN` 按会话指定语言）；开发前端热更新时可并行运行 `npm run dev`（`vite.config.ts` 已自动将 `/api` 代理至 `127.0.0.1:8000`）。

首次使用可选择快速预设，先用快速网格求解，在「结果」检查分层密度和碳收支，再用「可信度」比较网格与时间步。若 BLAS 线程争用导致计算缓慢，启动前可设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`。

### 2. Docker Compose

```bash
docker compose up --build -d
```

Compose 将 `8000` 端口发布到宿主机，提供 `/api/health` 健康检查。默认本地模式可匿名计算；对外部署前请限制网络访问并配置认证，勿直接公开默认服务。`openfoam-worker` 属于可选的 `production` profile，不随上述命令启动。

### 3. 离线单文件版本

```bash
npm run build:offline
```

生成的 `dist-offline/index.html` 内嵌 Three.js、样式、字体、完整中英双语词典（`?lang=en|zh-CN` 与顶栏 `EN / 中文` 切换均完全离线可用）与 WebWorker 精简核，可在无后端环境下直接用现代浏览器打开运行。

---

## 环境变量配置

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CVI_MAX_CONCURRENT_JOBS` | `2` | 后端最大并行 FVM 求解线程数（范围 `1..8`） |
| `CVI_MAX_PENDING_JOBS` | `4` | 允许排队等待的额外请求容量（范围 `1..16`） |
| `CVI_CACHE_SIZE` | `24` | 仿真结果 LRU 缓存条目上限（范围 `0..128`） |
| `CVI_LOG_LEVEL` | `INFO` | Python 日志级别 |
| `CVI_BENCHMARK_SERIAL` | 未设置 | 置 `1` 串行执行文献基准，适合多进程受限的环境，不改变评分 |
| `CVI_REQUIRE_AUTH` | 按认证配置判断 | 置 `1`/`true` 要求登录后提交计算；需先配置可用的认证方式 |
| `CVI_CORS_ORIGINS` | 本地 Vite/FastAPI 源列表 | 逗号分隔的允许跨域来源（可显式配置 `*`） |

云端/生产部署环境变量（`GOOGLE_CLIENT_ID`、`GOOGLE_CLIENT_SECRET`、`AUTH_SESSION_SECRET`、`DATABASE_URL`、`BLOB_READ_WRITE_TOKEN`、`CVI_USER_MAX_CONCURRENT_JOBS`、`CVI_ADMIN_EMAILS`、`CVI_OPENFOAM_WORKER_URL`、`PUBLIC_BASE_URL`）请参见[Vercel 与生产级部署指南](docs/deployment/vercel-and-production.md)。

---

## 后端 API 端点

FastAPI 在 `/docs` 提供交互文档，在 `/openapi.json` 提供接口定义。全部 `/api/*` 端点均支持 `Accept-Language: en | zh-CN` 语言协商（返回 `Content-Language` 与 `Vary: Accept-Language`，默认 `"zh-CN"`，采用写时复制后置本地化实现跨语言切换 `< 1 ms` 缓存命中）。Python 客户端与 Jupyter 算例位于 `examples/`。

- **健康检查、遥测与审计**：
  - `GET /api/health`：返回服务版本、运行时长、活跃任务数、LRU 缓存统计、队列模式及引擎能力声明。
  - `GET /api/metrics` 与 `GET /api/metrics/prometheus`：返回累计仿真/扫描次数、取消/失败计数、平均求解耗时、缓存命中指标及 Prometheus 监控指标导出。
  - `GET /api/audit/logs`：查询 RBAC 审计日志（开启认证时需管理员权限）。
- **认证（Google OAuth 2.0）**：
  - `GET /api/auth/me`、`GET /api/auth/google/login`、`GET /api/auth/google/callback`、`POST /api/auth/logout`：会话查询、PKCE 登录发起、回调签发会话与退出登录。
- **耦合求解与流式推送**：
  - `POST /api/simulate` 与 `POST /api/simulate/stream`：同步 JSON（带 `X-Cache: HIT|MISS`）或 SSE 流式耦合求解（支持断连协同中止），支持可选 M6/M7 `microstructureModel`（`"m7-dual-scale-tow"`）与 `kineticsModel`（`"m6-propane-pathway"` / `"m6-high-t-soot"` / `"m7-high-t-pah-soot"` 及条件 `1450 °C` / `0.25 kPa` 窗口）、可选 `wallReactionMode`（`"off"` / `"graphite-wall"`），以及四通道碳守恒、双尺度与重质 PAH（`C₁₆H₁₀`）遥测。
- **参数扫描与多目标寻优**：
  - `POST /api/sweep` 与 `POST /api/sweep/stream`：同步或 SSE 逐点流式参数扫描与 Pareto 评分推荐。
  - `POST /api/optimize`：代理辅助多目标 Pareto 寻优。
- **网格、时间步与不确定度研究**：
  - `POST /api/mesh-study`：固定工况运行 `fast`/`standard`/`fine` 三档求解网格，返回终态指标与可估计时的 GCI。
  - `POST /api/time-study`：固定网格比较 4/8/16 宏步的密度、增重、结壳比及守恒诊断。
  - `POST /api/uncertainty`：按输入范围执行拉丁超立方采样（LHS），返回平均/分层密度分位带及终态 Spearman 秩相关。
- **文献验证、独立盲测与参数标定**：
  - `GET /api/validation/benchmarks` 与 `POST /api/validation/run`：文献案例目录与回归输出。在「结果 → 可信度」运行标准网格基准并导出 JSON（`CVI-7/1` 将平均增密误差、最差端点、径向 RMSE 和碳收支分开判定；详见[固定指标与回归命令](docs/research/validation-and-calibration.md#固定验收协议-cvi-71)）。
  - `GET /api/validation/blind-catalog` 与 `POST /api/validation/blind`：全部 **6 组已验证独立国际期刊盲测数据集**与 **12 套冻结预设**（5 套 M0–M5 + 3 套 M6 + 4 套 M7 可选预设；`jeong2019-kicet`、`nam2020-vast`、`benzinger1998-1999-part23`、`vignoles2012-lcts-propane`、`park1994-krict-propane`、`sohda1997-tanso-methane`；共 45 工况、125 空间读数、15 丙烷工况；`scorecard` 恒为 `None`）的只读目录（含 `gapLedger`）与冻结参数运行接口，支持断连/中止取消（`HTTP 499`）及 `PRESET_METHANE_ONLY`（`仅甲烷`）/ `PRESET_PROPANE_ONLY`（`仅丙烷`）对称自动跳过。详见[独立盲测 GT 注册表 *(英文)*](docs/research/independent-gt-registry.md)。
  - `POST /api/calibrate` 与 `POST /api/calibrate/multi`：单参数 `kineticScale` 反演或带 95% 置信区间（`ci95`）、按炉次隔离盲测及强化防泄漏/物理边界/组分收敛入库守卫（`intakeAudit`）的多参数正则化联合标定。本地预检命令为 `python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json [--strict]`；参见[合成请求示例](examples/furnace-campaign.synthetic.json)和[实炉数据工作流](docs/research/validation-and-calibration.md)。示例数据不代表实测精度。
- **自定义气相机理**：
  - `POST /api/mechanism/check`：以 `{yaml, gas, carrier}` 验证自定义 Cantera 机理。运行时把源文本写入 `config.mechanismYaml`。
- **后台任务**：
  - `POST /api/jobs`、`/api/jobs/mesh-study`、`/api/jobs/uncertainty`、`/api/jobs/optimize`：提交后台仿真、研究或优化任务。
  - `GET /api/jobs`、`GET /api/jobs/{job_id}?result=true`、`DELETE /api/jobs/{job_id}`：列出持久化任务、查询进度/读取结果或请求中止。默认进程内队列与云端持久化队列（Vercel Queues + Postgres/Blob）不同，重启后不能依赖内存中的任务继续执行。
- **OpenFOAM 扩展**：
  - `GET /api/openfoam/status` 与 `POST /api/openfoam/export-case`：查询 OpenFOAM + Cantera 运行时可用性并导出可运行的 OpenFOAM v2406 + Cantera 算例压缩包。
- **无损三维场产物**：
  - `GET /api/artifacts/{artifact_id}/meta`、`/slice`、`/line`、`/vtu`：获取全分辨率场元数据、二维切片、三维沿线采样与 ParaView VTK XML（`.vtu`）文件。
- **热力学应力分析**：
  - `POST /api/mechanics/analyze`：基于增密结果场执行冷却热应力与翘曲单向力学分析。
- **工厂数字孪生（PLC 回放）**：
  - `POST /api/twin/parse-plc`、`POST /api/twin/replay`、`GET /api/twin/runs`、`DELETE /api/twin/runs/{run_id}`：将实炉 PLC CSV 解析为工艺段、对照 QC 实测回放并管理归档记录。

### 扩展工况和场数据

- 工艺段采用分段准稳态边界，渐变温度在耦合步取样。段前翻转支持对称装填，去积碳按网格表层深度还原初始毡密度，保留骨架和几何。
- 渗透率和扩散率采用沿炉轴和横向的对角倍率。STL 和在线工作台的 STEP 导入采用居中的封闭三角面，在三维网格进行分数体素化。STEP 单位从文件读取，浏览器通过 [occt-import-js](https://github.com/kovacsv/occt-import-js/tree/0.0.23)（LGPL-2.1）转换成毫米。
- VTU 导出使用重采样后的笛卡尔可视化网格，坐标单位为米。网格研究使用原始求解网格。运行记录包含参数哈希、求解器版本、网格档位及标定来源。
- HTML 工程报告保留视口截图并跟随当前界面语言（`en` / `zh-CN`），PDF 使用浏览器打印，Word 导出提供同语言的可编辑正文与数据表。
- 在线工作台可在「工艺 → 自定义气相反应机理」导入 Cantera YAML，示例见[甲烷机理演示](examples/methane_mechanism_demo.yaml)。文件须为单个内联理想气体相，匹配当前前驱体、输运组分及载气。表面沉积沿用内置模型，使用自定义机理的工况需要重新验证。
- 可选三维面对面辐射以体素边界为漫射灰体面，用 48 条余弦加权射线求视角系数，校正互易性和行和后迭代求解辐射度。气腔为透明介质，炉壁按工艺设定温度、进出口按 `300 K` 处理。多孔毡内部保留原有辐射导热近似。
- 两尺度模式适用于恒定工况下的平板单层或堆叠。反应器只计算初始稳态气场，每块平板以 48 个厚度控制体更新反应、扩散和孔隙率，随后按体积守恒投影到炉体网格。局部模型采用两侧等浓度边界和等效碳源，增密对反应器气场的反馈由双向耦合模式计算。
- 两尺度模式的出口碳通量由初始反应器出口和预制体摄碳的变化估计，保留初始反应器碳平衡差额。内置甲烷机理的被动示踪量计入出口碳量，并不辨识副产物的实际组成。
- 两尺度回放的碳利用率按相邻帧间的实际沉积量与供碳量计算。初始帧及 API 终态汇总使用对应时刻的沉积与供碳速率之比。

---

## 自动化测试

```bash
# 前端类型检查 + 单元测试（含中英双语完整性检查） + 标准与离线构建
npx tsc --noEmit && npm test && npm run build && npm run build:offline

# 后端完整测试（包含真实多物理场求解，可能需要数分钟）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q

# 定向复核 M0–M7 固定验收、收敛、STP、M3/M4/M6/M7 物理、独立盲测 GT、后端双语、实炉入库与三维网格回归
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q \
  tests/backend/test_fixed_acceptance.py \
  tests/backend/test_li2008.py \
  tests/backend/test_species_convergence.py \
  tests/backend/test_boundary_consistency.py \
  tests/backend/test_m3_microstructure_kinetics.py \
  tests/backend/test_3d_volume.py \
  tests/backend/test_layout_audit.py \
  tests/backend/test_m4_validation_and_physics.py \
  tests/backend/test_m5_blind_gt_and_i18n.py \
  tests/backend/test_m6_propane_kinetics.py \
  tests/backend/test_m6_methane_high_t_soot.py \
  tests/backend/test_m7_dual_scale.py \
  tests/backend/test_m7_pah_soot.py

# 工业多炉次标定包预检 CLI（普通模式告警演示，--strict 拦截合成/缺省字段文件）
python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json

# P0–P3 V&V、OpenFOAM 算例导出与 Vercel 配置单元测试门禁（与 CI 一致）
python -m unittest \
  tests/backend/test_p0_physics_and_calibration.py \
  tests/backend/test_p1_openfoam_and_artifacts.py \
  tests/backend/test_p2_production_loop.py \
  tests/backend/test_p3_platform_and_vercel.py -v
```
