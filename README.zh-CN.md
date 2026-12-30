# CVI Lab · 碳毡多物理场增密仿真工作台

[English](README.md) | **简体中文**

**CVI Lab** 是面向 C/C 复合材料碳毡**化学气相渗透（Chemical Vapor Infiltration, CVI）**工艺的交互式三维多物理场仿真与验证工作台。用于模拟甲烷（$\text{CH}_4$）或丙烷（$\text{C}_3\text{H}_8$）等碳源气体在炉内的流动、加热、气相裂解、向多孔碳预制体内部的扩散与热解碳沉积过程——帮助工艺工程师和材料研究者在投炉前定量权衡**芯部均匀致密化**、**表层结壳封孔**与**气相炭黑损耗**。

> **能力与诚信边界声明**：CVI Lab 是**工程多物理场研究与代理工作台**，不是已通过实炉精度认证的数字孪生。每次求解都会同步输出碳守恒、流量平衡、收敛状态与模型适用窗口告警；所有文献检验均严格区分固定基线、可选试算与只读独立盲测。

[在线体验](https://carbon-felt-cvi-lab.vercel.app/) · [快速启动](#快速启动) · [物理模型选型指南](#物理模型选型指南) · [定量可信度与边界](#定量可信度与诚实边界) · [API 概览](#后端-api-概览) · [研究文档](#研究文档)

## 这个项目能做什么

### 1. 炉膛装料与多段工艺建模
- **7 种内置炉内排布 + CAD 导入**：单块平板、多层叠放、中心气道、同心环、三维侧流料架、错层料架与直立薄壁圆筒，并支持 **STL / STEP** 预制体直接导入体素化。
- **3 种工业加热方式**：电阻热壁加热（单温区或三温区）、高频感应线圈热壁（含涡流与趋肤效应）以及直接通电内热外冷 **E-CVI** 焦耳热。
- **多段工艺程序**：支持分段升温、温压与气氛切换、脉冲 **P-CVI**、段间上下翻转与表层去积碳操作。

### 2. 2D 轴对称与全 3D 耦合有限体积（FVM）后端（`backend/cvi_sim`）
- **流场**：交错网格（MAC FVM）求解变物性 Navier–Stokes–Brinkman，支持按需开启变密度或 Boussinesq 热浮升自然对流（`buoyancyMode`），随孔隙演化实时更新渗透率。
- **热场与辐射**：全隐式 Newton 耦合能量方程与 P1 辐射传输（可选 3D 漫灰面对面辐射、Danckwerts 入口热边界，以及通过 `axialWallProfileMode` 显式给定非等温预热/轴向壁温分布）。
- **电磁场**：复矢量磁位 Helmholtz 方程求解感应涡流，直流电势方程求解 E-CVI 电流密度与焦耳热。
- **反应动力学、炭黑、外覆壳与微结构演化**：覆盖**甲烷**与**丙烷**多组分裂解沉积、可选双层多环芳烃（萘 $\text{C}_{10}\text{H}_8$ + 芘 $\text{C}_{16}\text{H}_{10}$）、慢速 $\text{CH}_4$ 旁路与线性热解碳守恒炭黑气溶胶输运、高温石墨壁面反应、可选**封孔后外部结壳层追踪**（`overcoatModel="external-crust"`），以及单尺度随机碳毡、**双尺度编织/针刺纤维束**或**一次炭化碳布层合体微裂纹**孔隙演化——默认零运行时 Cantera 依赖，同时支持自定义 Cantera YAML 导入与 **OpenFOAM + Cantera** 算例包导出。

### 3. 交互式三维可视化与工艺分析（`src/`）
- **Three.js 8 物理场实时云图**：表观密度、开孔孔隙率、温度、相对表压、气相组分 / Thiele 模数 $\Phi$、电磁场、表观流速与体积沉积速率。
- **三维探针与剖切**：支持 `XY` / `ZY` / `XZ` 自由切片、剖切透视、气动羽流颗粒、热电偶测点与悬停实时数值读数。
- **工艺寻优与工程交付**：SSE 流式参数扫描、代理辅助多目标 Pareto 寻优、单向冷却残余应力与翘曲分析、工厂 PLC CSV 日志回放、ParaView `.vtu` 全分辨率导出，以及中英双语（`EN / 中文`）可打印 HTML 与可编辑 Word（`.docx`）报告。

### 4. 可信度验证、实炉标定与独立盲测
- **内建数值审计**：四/五通道碳收支（气相出口 + 碳毡沉积 + 外部结壳层 + 壁面沉积 + 炭黑气溶胶）、氢原子与流量平衡、固体质量守恒残差、STP 入口边界审计、网格/时间步敏感性与拉丁超立方（LHS）不确定度分析。
- **实炉标定与防泄漏护栏**：支持单参数 `kineticScale` 或正则化多参数联合标定、按炉次严格隔离训练/留出盲测、95% 置信区间输出，以及独立预检 CLI（`python -m backend.cvi_sim.intake_audit`）。
- **内置文献基准与盲测面板**：在「结果 → 可信度」一键复算 `CVI-7/1` 固定基线、`Li 2008` 跨工况复核，以及只读 **8 组国际期刊 / 55 工况 / 138 空间读数**（26 套冻结预设）独立盲测。

```mermaid
flowchart LR
    A["1. 装料与工艺设置<br/>7 种排布 / CAD · 加热方式<br/>气氛与多段工艺程序"] --> B["2. 耦合 FVM 求解<br/>流场 · 热/辐射 · 电磁<br/>组分/PAH/炭黑 · 孔隙演化"]
    B --> C["3. 三维交互工作台<br/>8 物理场 · 切片 · 探针<br/>双语报告 · VTU 导出"]
    B --> D["4. 工程闭环<br/>扫参 · Pareto · 力学应力<br/>实炉标定 · 盲测 · OpenFOAM"]
```

## 快速启动

需要 **Node.js 22+**（22.6+ 支持内置 TypeScript 测试）与 **Python 3.12**。

### 本地单源启动（推荐）

```bash
# 1. 构建前端静态资源
npm ci && npm run build

# 2. 启动 Python FVM 后端（同源托管 API 与前端界面）
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

浏览器打开 `http://localhost:8000/` 即可使用（可附加 `?lang=zh-CN` 或 `?lang=en` 指定语言，也可随时通过顶栏 `EN / 中文` 原地切换）。前端开发热更新可在另一终端运行 `npm run dev`（`vite.config.ts` 自动代理 `/api` 到 `:8000`）。

### Docker Compose 与零后端离线单文件

```bash
docker compose up --build -d  # 暴露 8000 端口与 /api/health；公网部署前请启用认证
npm run build:offline         # 生成内嵌 WebWorker 3D 工作台的 dist-offline/index.html
```

### 三种运行模式对比

| 运行模式 | 适用场景 | 限制说明 |
|---|---|---|
| **在线 Python FVM（默认）** | 2D/3D 耦合求解、多段工艺、扫参、Pareto 寻优、实炉标定、独立盲测、VTU 导出 | 须核查碳守恒、网格/时间步收敛与适用窗口告警 |
| **离线单文件** | 无后端环境下演示炉内排布、浏览 3D 场与定性工艺趋势 | 精简 WebWorker 内核，不支持固定验收、高级 M3–M10 物理模型、盲测或标定 |
| **OpenFOAM + Cantera 扩展** | 导出可运行的 OpenFOAM v2406 + Cantera 算例包对接外部集群/容器求解 | 依赖外部 Linux/Docker/K8s 运行时；下文 FVM 定量精度不适用于该引擎 |

## 物理模型选型指南

为保证历史回归逐位稳定，默认保持 `legacy` 模型；实际工程研究可在「求解」步骤按工况按需启用对应的一级物理模型：

| 工程场景 / 预制体类型 | 推荐选项配置 | 适用窗口与说明 |
|---|---|---|
| **固定基线复算 / 快速试算** | 默认（`legacy`、固定迭代） | 与冻结 `CVI-7/1` 基线逐位一致 |
| **无规碳毡 · 常规甲烷 ICVI** | `speciesConvergenceMode="adaptive"`（`ω=0.7`）、`microstructureModel="ts-bosanquet"`（或 `rikvold-stell-ts`）、`kineticsModel="m3-lh-pathway"` | 标准 `800–1300 °C`、`1–100 kPa`；在 `~1050–1120 °C、15–35 kPa` 可叠加 `textureDensityModel="zhang2002-h2-ch4"` |
| **高温 / 低压 / 高氢甲烷与热石墨壁** | `kineticsModel="m9-methane-creck-pah"`（七组分 CRECK 双层 PAH $\text{C}_{10}\text{H}_8$/$\text{C}_{16}\text{H}_{10}$ + 直接 C1 + 线性石墨炭黑）+ `wallReactionMode="graphite-wall"` | 条件放开 `800–1450 °C` 与 `0.25–100 kPa`；最适强 $\text{H}_2$/低压甲烷与 `1300/1400 °C` 拐点；亦保留 `m7-high-t-pah-soot` 与 `m6-high-t-soot` |
| **丙烷（$\text{C}_3\text{H}_8$）CVI · 双层 PAH 与炭黑** | `kineticsModel="m9-propane-2tier-pah"`（八组分双层 PAH $\text{C}_{10}\text{H}_8$/$\text{C}_{16}\text{H}_{10}$ + 慢速 $\text{CH}_4$ 旁路 + 线性热解炭黑 + 低压边/基面 $\text{H}_2$ 闭合） | 仅限内置丙烷（`800–1450 °C`、`0.25–100 kPa`，严格 C/H 守恒）；亦保留 `m8-propane-pah` 与五组分 `m6-propane-pathway`（`800–1300 °C`） |
| **2.5D/3D 未浸渍编织/针刺纤维束预制体** | `microstructureModel="m7-dual-scale-tow"`（X 射线 CMT 锚定束内微孔 + 束间大孔） | 可解析 `12–24 µm` 束间涂层与束内堵孔；无规随机碳毡建议仍用 `ts-bosanquet` |
| **一次炭化碳布/树脂炭层合体（$\varepsilon_0 \approx 12\text{–}35\%$）** | `microstructureModel="m8-laminate-crack"`（微裂纹等效缝宽 $H_{c0}=11.46\text{ }\mu\text{m}$、`8%` 闭孔阈值、各向异性渗透） | 仅限一次炭化树脂/沥青炭碳布层合体；**严禁**用于原始碳毡、泡沫或未浸渍 2.5D 纤维束（$\varepsilon_0 > 45\%$ 自动告警） |
| **封孔后表层结壳与去积碳** | `overcoatModel="external-crust"`（建议配合 M9 动力学与 `substepConservationMode="reconcile-outlet"`） | 气相侧追踪外部热解碳结壳（`W1` 单位分解 + 界面封孔扼流），严格五通道 C/H 守恒并支持先去壳后切削 `surfaceStrip` / `flip` |
| **工业炉浮升羽流与轴向预热** | `buoyancyMode="variable-density"`（或 `"boussinesq"` / `"off"`）、`axialWallProfileMode`（`"preheat-ramp"` / `"trapezoid"` / `"tabulated"`）、`inletGasTempC` | 解析工业炉顺流/逆流热浮升回流（$Gr \sim 10^6\text{–}10^8$）与显式预热/热电偶轴向壁温（三维建议配 `radiationMode="surface"`）；默认 `"legacy"` / `"off"` 逐位不变 |
| **多件三维炉膛与长周期工艺** | `thermalBoundaryMode="danckwerts-pid"`、`substepConservationMode="reconcile-outlet"`（或 `"pfr-damped"`） | 消除三维入口冷壁辐射汇与子步碳漂移；另有试验性 `molarExpansionFlow`（耗时约增 3.5×） |

## 定量可信度与诚实边界

所有高级物理模型均严格源自国际同行评审一级反应机理、同步辐射 X 射线 CMT 与独立层合体表征文献，**对全部盲测数据集零拟合、零调参**。

| 验证层级 | 数据范围与协议 | 核心定量表现 | 诚实局限与缺口 |
|---|---|---|---|
| **固定基线（`CVI-7/1`）** | 3 篇文献 7 个单件代理案例（`Benzinger 1999`、`Tang 2018`、`Li 2006`），名义 `legacy`、标准网格 4 宏步 | 平均增密误差 **`9.14%`**、最大端点 `20.36%`、Li 径向 RMSE `0.2852 g/cm³`、最大碳差 `0.547%` | 仅覆盖 3 篇论文与 6 个径向测点；所有试算模型均不计入 `CVI-7/1` 达标评分 |
| **跨工况复核（`Li 2008`）** | 2 种纤维体积分数（`7.1%` / `14.2%`）、11 个均密度、28 个轴向切片、5 种边界对照 | M3 试算将 `14.2%` RMSE 由 `0.151 → 0.041 g/cm³`（`p90` `0.122 → 0.073`） | 同属卡尔斯鲁厄体系；`7.1%` RMSE 在 M3 下偏高；环隙假设可翻转 30 h 梯度方向 |
| **独立盲测集**（只读、零拟合、26 套冻结预设） | **8 组国际期刊 · 55 个工况 · 138 个空间读数 · 15 个丙烷工况**（`jeong2019`、`nam2020`、`benzinger23`、`vignoles2012`、`park1994`、`sohda1997`、`burgio2014`、`sohda1998`） | • **甲烷（`Jeong / Burgio / Sohda`）**：`m9-methane-creck-pah + wall` 将 `Jeong P5 (95% H₂)` 提升 `11.6×`（`0.76 → 8.84 nm/h`，`P100 = 154.5`），修正 `Burgio CVI3` 炭黑失控（`55.9% → 6.5%` vs. CRECK `5.5%`），复现 `Sohda 3B` `1300/1400 °C` 拐点；`m7-high-t-pah-soot + wall` 仍保持最低等温 `Sohda 3A` RMSE（`2.01 µm/h`）<br>• **丙烷（`Vignoles 2012 / Park 1994`）**：`m9-propane-2tier-pah` 将 0D CRECK 炭黑 MAE 降 `4.0×`（`16.3% → 4.1%`），`Vignoles` 泡沫 MAPE 降至 `13.6%`（`20.9/33.0 µm`）、双尺度大孔芯部 MAPE 降至 `116–119%`，`Park` `dual` RMSE 降 `-28%`（`0.101`、$r=0.675$、$\Delta\rho_{\text{S-C}}=0.024$）、`laminate` 降 `-20%`（`0.115`）<br>• **层合体（`Nam 2020`）**：`m8-laminate-crack` 将 `≥60 kPa` 平台高估削减 `70–93%`，达最佳 RMSE `0.0382 g/cm³`<br>• **外覆结壳与轴向预热（`Burgio / Park / Sohda`）**：`overcoatModel="external-crust"`（`W1 + choke`）突破 `Burgio CVI3` 的 `0.1786 µm/h` 封孔上限（加密网格均速 `0.569` / 峰值 `0.852 µm/h`，`O/I = 8.47×`），`Park` 表 4 `BotSpR = 0.9411`（`No. 3/4` 精确 `0.000`、三维 `Bot >> Top` `4.1–4.5×`、体密度 RMSE 改善至 `0.0999` / `0.1083`），复现 `Sohda 3B 1400 °C` 过早堵孔（`1.226 → 0.976 g/cm³` vs. `0.972`，`+0.37%`）；引入已发表 `Sohda` 图 2 `T(y)` 将 M9 `3A` RMSE 降低 `-10.5% / -19.6%`（`4.82 → 4.32 / 3.88 µm/h`） | • **工业级实测缺口**：大筒实测 `large_tube_experimental` **`3 / 3`（由 ENEA `ID = 300 mm` 中试炉附带试样尺寸/图 6 氦骨架密度限定说明达成）**；**多层完整炉（`0 / 3`）**与**独立工业盲测（`0 / 10`）**仍待实炉数据闭环<br>• **诚实证伪边界**：`Sohda 1998` `15/9 = 1.96×` 在等温 452 组分 CRECK（`0.99×`）与耦合热浮升（$Gr_{D_h} \le 0.087$、`0.0%` 回流、`0.976×`）下均被证伪；`Burgio`（`Gr = 3.4`、`0.0%` 回流）亦非浮升主导<br>• **残余 M9/M10 局限**：`Burgio CVI1/2` 低温上限与 `CVI3` 亚毫米表皮分辨率、`Park No. 1/5` 高估与 `No. 8` 未封孔结壳、`Sohda 3B 1100/1300 °C` 壳层厚度、`P5-2` 细网格边界层敏感性及氧化铝陶瓷仍待后续阶段 |

若需接入真实工厂多炉次数据进行无泄漏标定与盲测验证，请参考 [examples/furnace-campaign.synthetic.json](examples/furnace-campaign.synthetic.json) 准备 JSON 后先执行本地严格预检：

```bash
python -m backend.cvi_sim.intake_audit path/to/campaign.json --strict
```

## 项目结构

```text
carbon-felt-cvi-lab/
├── backend/
│   ├── app.py                   # FastAPI 服务、SSE 流式接口、OAuth、后台任务与 /docs
│   └── cvi_sim/
│       ├── solver_coupled.py    # 宏步/子步多物理场耦合与碳/质量守恒审计
│       ├── solver_flow.py       # 2D-RZ 与 3D 交错网格 MAC Navier–Stokes–Brinkman + 变密度浮升对流
│       ├── solver_thermal.py    # 全隐式 Newton 传热 + P1 / 3D 面对面辐射 + 轴向预热壁温分布
│       ├── solver_em.py         # 高频感应 Helmholtz 与直流 E-CVI 焦耳热
│       ├── solver_species.py    # 多组分输运、非线性自适应 Picard 收敛与炭黑气溶胶
│       ├── m6_propane_kinetics.py / m6_methane_kinetics.py / m7_pah_kinetics.py / m8_propane_pah_kinetics.py
│       ├── m9_methane_creck_kinetics.py / m9_propane_2tier_kinetics.py  # 统一双层 PAH 与线性炭黑动力学
│       ├── m7_dual_scale.py / m8_laminate.py  # 双尺度纤维束与碳布层合体裂纹孔隙演化
│       ├── m10_overcoat.py      # 封孔后外部结壳层与切割网格外界面追踪
│       ├── blind_validation.py  # 8 集 / 26 预设只读独立期刊盲测套件
│       ├── calibration.py / intake_audit.py / digital_twin.py / optimizer.py / openfoam_engine.py
│       └── persistence.py / queue_jobs.py / i18n_backend.py
├── src/                         # TypeScript + Three.js 3D 工作台、EN/ZH 双语界面与工程报告
├── examples/                    # 三维排布审计 CLI、Cantera YAML 示例、合成实炉标定模板
├── tests/                       # 前端 Node/TS 单测 + 后端 pytest/unittest V&V 回归套件
└── docs/                        # 研究文档、独立盲测 GT 注册表、里程碑归档与生产部署指南
```

## 后端 API 概览

FastAPI 在 `/docs` 提供交互式文档（`/openapi.json` 提供接口定义）。全部 `/api/*` 接口均支持 `Accept-Language: zh-CN | en` 缓存无损双语响应。

| 接口分组 | 核心端点 |
|---|---|
| **仿真求解与流式推送** | `POST /api/simulate`、`POST /api/simulate/stream`（SSE + 断连协同中止）、`POST /api/mechanism/check` |
| **后台持久化任务** | `POST /api/jobs[/mesh-study\|uncertainty\|optimize]`、`GET /api/jobs`、`GET /api/jobs/{id}?result=true`、`DELETE /api/jobs/{id}[?force=true]` |
| **收敛与文献验证** | `POST /api/mesh-study`、`POST /api/time-study`、`POST /api/uncertainty`、`POST /api/validation/run`、`GET /api/validation/blind-catalog`、`POST /api/validation/blind` |
| **扫参、寻优与标定** | `POST /api/sweep[/stream]`、`POST /api/optimize`、`POST /api/calibrate`、`POST /api/calibrate/multi` |
| **场导出、力学与孪生** | `GET /api/artifacts/{id}/{meta,slice,line,vtu}`、`POST /api/mechanics/analyze`、`POST /api/twin/{parse-plc,replay}`、`POST /api/openfoam/export-case` |
| **健康、监控与认证** | `GET /api/health`、`GET /api/metrics[/prometheus]`、`GET /api/audit/logs`、`/api/auth/{me,google/login,google/callback,logout}` |

**常用环境变量**：`CVI_MAX_CONCURRENT_JOBS`（默认 `2`）、`CVI_MAX_PENDING_JOBS`（`4`）、`CVI_CACHE_SIZE`（`24`）、`CVI_BENCHMARK_SERIAL`（受限环境设为 `1`）、`CVI_REQUIRE_AUTH`、`CVI_CORS_ORIGINS`。云端部署（Vercel + Google OAuth + Neon Postgres + Vercel Blob + Vercel Queues）详见[Vercel 与生产级部署指南](docs/deployment/vercel-and-production.md)。

## 自动化测试

```bash
# 前端类型检查、单测（含双语词典完整性校验）及标准/离线双构建
npx tsc --noEmit && npm test && npm run build && npm run build:offline

# 后端全量 pytest 套件及快速 P0–P3 V&V / OpenFOAM / 平台部署单元测试
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q
python -m unittest discover -s tests/backend -p "test_p*.py" -v

# 工业多炉次标定包本地预检 CLI
python -m backend.cvi_sim.intake_audit examples/furnace-campaign.synthetic.json
```

## 研究文档

- [独立盲测 GT 注册表与复核账本 *(英文)*](docs/research/independent-gt-registry.md) — 完整 §5 元数据卡（8 集 / 55 工况 / 138 空间读数）、原始实验真值表、冻结模型盲测复核（26 预设）、34 条排除候选清单与缺口追踪。
- [研发里程碑归档与扩展求解说明（M0–M10） *(英文)*](docs/research/milestone-history.md) — 历次阶段数值消融归档，以及面对面辐射、两尺度、CAD 导入与自定义机理技术说明。
- [标定与验证方法说明](docs/research/validation-and-calibration.md) — `CVI-7/1` 固定验收协议、`Li 2008` 五边界敏感性、三维排布复核与实炉标定工作流。
- [多物理场综述](docs/research/cvi-multiphysics-review.md) · [数值架构设计](docs/research/numerical-architecture.md) · [研发与验证规范](docs/research/rd-validation-spec.md)

## 领域关键词

`化学气相渗透 (CVI)` · `等温化学气相渗透 (ICVI)` · `脉冲 CVI (P-CVI)` · `通电直接加热 CVI (E-CVI)` · `碳/碳复合材料 (C/C Composites)` · `碳毡增密` · `2.5D/3D 针刺预制体` · `碳布层合体微裂纹` · `热解碳 (PyC)` · `甲烷/丙烷裂解动力学` · `重质多环芳烃 (PAH) 与炭黑` · `双尺度纤维束孔隙` · `Knudsen 扩散` · `Thiele 模数` · `有限体积法 (FVM)` · `Navier–Stokes–Brinkman` · `P1 辐射传热` · `高频感应加热` · `OpenFOAM` · `Cantera` · `Three.js` · `ParaView VTU` · `Chemical Vapor Infiltration` · `Carbon Felt Densification` · `Multiphysics Simulation`
