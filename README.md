# CVI Lab · 碳毡多物理场增密实验室

用于 C/C 复合材料碳毡化学气相渗透（CVI）的工艺研究工作台。可以建立装料与温压程序，用 Python/SciPy 有限体积法（FVM）计算增密过程，在 Three.js 中查看局部物理场，再用文献或独立炉次数据检验结果。**这是工程代理模型，不是已通过实炉精度认证的数字孪生。**

[快速启动](#快速启动) · [精度与限制](#定量可信度边界) · [后端 API](#后端-api-端点) · [测试](#自动化测试) · [标定与验证方法](docs/research/validation-and-calibration.md)

[后续研发任务书（Gemini 交接）](docs/research/gemini-handoff.md) · 包含冻结基线、复算命令、组分自适应收敛任务和分阶段验收标准。

| 使用方式 | 适合的任务 | 限制 |
|---|---|---|
| 在线 Python FVM（默认） | 轴对称或三维求解、时间表、场探针、扫描、标定、可信度研究 | 网格、边界和反应机理影响结果；需核查守恒和收敛 |
| 离线单文件 | 演示装料、查看三维场和探索趋势 | WebWorker 精简核，不等价于后端 FVM，不能运行固定验收或标定 |
| OpenFOAM 扩展 | 导出算例包、对接外部求解环境 | 执行需要额外运行时；本文的精度数据不适用于该引擎 |

## 核心能力

- **分步耦合求解后端 (`backend/cvi_sim`)**：宏步更新准稳态气相、流动与温度，子步累积沉积量，孔隙结构反馈到后续求解。
  - **流场 (`solver_flow.py`)**：2D 轴对称或全三维交错网格（MAC FVM）求解变物性 Navier–Stokes–Brinkman + Boussinesq 自然对流，结合 Kozeny–Carman 渗透率演化。
  - **热场 (`solver_thermal.py`)**：全隐式 $2N\times 2N$ Newton 耦合求解能量方程与 P1 辐射传输方程，覆盖电阻加热管、感应耦合外热壁与 E-CVI 内热外冷反梯度。
  - **电磁场 (`solver_em.py`)**：复矢量磁位 Helmholtz 方程求解高频感应线圈涡流与趋肤效应；三维/轴对称直流电势 $\nabla\cdot(\sigma_{\mathrm{eff}}\nabla\varphi)=0$ 求解 E-CVI 电流密度与焦耳热。
  - **沉积与微结构 (`solver_species.py`, `materials.py`)**：内置甲烷模型分别输运 CH₄、C₂H₄、C₂H₂、PAH 和 H₂，另以被动碳示踪量核算含碳副产物。支持比表面积演化、分子与 Knudsen 扩散、可选双孔径近似和闭孔阈值 0.06。丙烷使用独立的简化路径。
- **三维可视化与工程工具 (`src/scene.ts`, `src/workbench.ts`)**
  - **8 个物理场视图**：密度、孔隙率、温度、压强、组分 / Thiele 模数、电磁、流场和沉积速率。沉积速率视图需要 Python FVM。
  - **实时三维点探针**：悬停任意切片平面或碳毡表面即可读取三维坐标 $(x,y,z)$ 与多物理场局部数值；支持等轴/正视/俯视/侧视预设视角、`XY`/`ZY`/`XZ` 自由切片、剖切模式、气动羽流颗粒与热电偶探针显示。
  - **快速预设与工艺程序**：从甲烷电阻炉、感应加热、直接通电 E-CVI、丙烷中心气道或料架侧向流等预设开始，支持分段温度、压力、气氛与流量。
  - **流式参数扫描与 Pareto 寻优**：SSE 实时推送扫描进度与可随时中止的耦合任务，自动标出兼顾高密度、高均匀性与低结壳比的推荐工艺点。
  - **工程报告与数据导出**：支持独立可打印 HTML 工程仿真报告（含 3D 截图、KPI、分层与探针表）、CSV 时序表、JSON 工况导入导出与高清 PNG 截图。
- **直立圆筒工业件 3D 装填**：新增 `竖直圆筒` 布局和“直立圆筒工业炉 (全3D)”预设，可表示 Zhou 2024 类薄壁圆筒碳毡/保温筒，底部进气沿内孔上升并向径向筒壁渗透；纤维半径 `fiberRadiusUm` 会同时改变比表面积、渗透率与有效扩散。
- **标定与盲测**：单参数反演 `kineticScale`，或联合反演动力学、活化能、热解碳密度、氢抑制和轴向扩散参数。多炉次标定按炉次划分训练与盲测，支持观测权重、分层密度误差和可辨识性检查。
- **可信度研究**：查看碳收支、流量不平衡、固体质量差和能量方程残差；比较网格与时间步，或用拉丁超立方采样估算增重和分层密度的分位数。分位带反映输入假设，不代表实测预测区间；方程残差不是独立的整炉热量收支。
- **服务运行与诊断 (`backend/app.py`, `backend/cvi_sim/runtime.py`)**
  - 有界线程池并发限流、客户端断开/AbortSignal 协同取消、SHA-256 内容寻址线程安全 LRU 缓存、SSE 旁路选择性 GZip 压缩、`X-Request-ID` 链路日志与安全响应头、`/api/health` 与 `/api/metrics` 遥测接口。

---

## 定量可信度边界

在「结果 → 可信度」选择**名义模型**和标准网格，运行文献基准并导出 JSON。`CVI-7/1` 固定 7 个案例、`standard` 网格、4 个宏步、名义参数、不拟合。Benzinger 三组和 Li 三组按增密端点计分，Tang 按瞬态曲线计分，末端不重复计入平均值。

| 指标 | 固定验收 `CVI-7/1` | 入口氢双位点试算 | 局部温氢饱和试算 | 工程目标 | 进阶目标 |
|---|---:|---:|---:|---:|---:|
| 七案例平均绝对增密误差 | 9.14% | 9.02% | 9.00% | ≤10% | ≤5% |
| 最大端点绝对增密误差 | 20.36% | 20.36% | 20.36% | ≤10% | ≤5% |
| Li 三组最大径向 RMSE（g/cm³） | 0.2852 | 0.0829 | 0.0468 | ≤0.10 | ≤0.05 |
| 最大累计碳收支差 / 入口碳量 | 0.547% | 0.547% | 0.243% | ≤1% | ≤0.1% |

**试算不替代固定验收。** 选择试算模型后，展开 Li 案例查看 5/15 mm 的预测偏差与内外差。两处数字化测点参与了模型开发；局部模型的最大径向 RMSE 低于 0.05，但 4 kPa 下 15 mm 单点仍低估 0.062 g/cm³，不能证明完整径向分布准确。当前工况需在「求解 → 动力学标定、浮力与辐射」单独选择。详见[模型与对照结果](docs/research/validation-and-calibration.md#局部温氢饱和试算)。

**跨工况复核。** 上表 7 个单件代理案例来自 3 篇文献，径向指标仅用 Li 2006 的 6 个测点。在「可信度」勾选「加跑 Li 2008」，另算[英文期刊实验对照](docs/research/validation-and-calibration.md#英文期刊跨工况复核)：两种初始纤维体积分数、11 个均密度读数、28 个切片读数。局部模型在标准网格 8 步下的 30 / 90 h 剖面 RMSE 为 **0.1971 / 0.0844 g/cm³**，未复现原来 0.05 的表现。结果单列，不参与拟合或固定评分，也不是独立实验室盲测。

**轴向差诊断。** 加跑时可选择[五种边界对照](docs/research/validation-and-calibration.md#li-2008-轴向差与边界敏感性)，比较模型时建议统一组分迭代为 8 或 16 次。展开剖面查看顶段与底段的密度差。2 mm 等温封端对照中，保持流量和保持流速给出的 30 h 轴向差方向相反；不要把估读环隙当成实测工装尺寸，也不要仅凭方向正确判断精度。

**排布覆盖。** 七种内置排布另有[三维数值复核与补充实验来源](docs/research/validation-and-calibration.md#排布复核与外部实验记录)。运行 `python -m examples.layout_audit --grid standard --model local` 检查分层、守恒和装料体积。默认装料三档网格的最大体积偏差已降到 0.12% 以内；这不代表密度场已网格无关，单件的分段取样也不能验证多件叠放。补充记录可在「可信度」查看来源、导出 JSON。

使用实炉数据时，先还原装料和工况，在「标定 → 多炉次标定与独立盲测」下载[合成模板](examples/furnace-campaign.synthetic.json)，替换为实际测量值，按炉次划分训练和盲测。提交后可分别查看两组误差、下载完整结果；不会自动覆盖当前工况。仓库不含独立工业炉精度认证数据。

## 快速启动

### 1. 本地开发 / 单源部署（推荐）

建议 Node.js 22.6+（测试使用内置 TypeScript 支持）和 Python 3.11，在仓库根目录执行：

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

打开 `http://localhost:8000/` 即可使用完整前后端多物理场工作台；开发前端热更新时可并行运行 `npm run dev`（`vite.config.ts` 已自动将 `/api` 代理至 `127.0.0.1:8000`）。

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

生成的 `dist-offline/index.html` 内嵌 Three.js、样式、字体与 WebWorker 精简核，可在无后端环境下直接用现代浏览器打开运行。

---

## 环境变量配置

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CVI_MAX_CONCURRENT_JOBS` | `2` | 后端最大并行 FVM 求解线程数（范围 `1..8`） |
| `CVI_MAX_PENDING_JOBS` | `4` | 允许排队等待的额外请求容量（范围 `1..16`） |
| `CVI_CACHE_SIZE` | `24` | 仿真结果 LRU 缓存条目上限（范围 `0..128`） |
| `CVI_LOG_LEVEL` | `INFO` | Python 日志级别 |
| `CVI_BENCHMARK_SERIAL` | 未设置 | 置 `1` 串行执行文献基准，适合多进程受限的环境，不改变评分 |
| `CVI_REQUIRE_AUTH` | 按认证配置判断 | 置 `1` 要求登录后提交计算；需先配置可用的认证方式 |
| `CVI_CORS_ORIGINS` | 本地 Vite/FastAPI 源列表 | 逗号分隔的允许跨域来源（可显式配置 `*`） |

## 后端 API 端点

FastAPI 在 `/docs` 提供交互文档，在 `/openapi.json` 提供接口定义。Python 客户端与 Jupyter 算例位于 `examples/`。

- `GET /api/health`：返回服务版本、运行时长、活跃任务数、LRU 缓存统计及引擎能力声明。
- `GET /api/metrics`：返回累计仿真/扫描次数、取消/失败计数、平均求解耗时及缓存命中指标。
- `POST /api/simulate` & `POST /api/simulate/stream`：同步 JSON（带 `X-Cache: HIT|MISS`）或 SSE 流式耦合求解（支持断连协同中止）。
- `POST /api/sweep` & `POST /api/sweep/stream`：同步或 SSE 逐点流式参数扫描与 Pareto 评分推荐。
- `POST /api/mesh-study`：固定工况运行三档求解网格，返回终态指标与可估计时的 GCI。
- `POST /api/uncertainty`：按输入范围执行 LHS，返回平均密度分位带及终态 Spearman 秩相关。
- `GET /api/validation/benchmarks`、`POST /api/validation/run`：文献案例目录与回归输出。
- **固定验收**：在「结果 → 可信度」运行标准网格基准并导出 JSON。`CVI-7/1` 将平均增密误差、最差端点、径向 RMSE 和碳收支分开判定。详见[固定指标与回归命令](docs/research/validation-and-calibration.md#固定验收协议-cvi-71)。
- `POST /api/calibrate/multi`：联合标定与按炉次隔离的盲测。参见[合成请求示例](examples/furnace-campaign.synthetic.json)和[实炉数据工作流](docs/research/validation-and-calibration.md)。示例数据不代表实测精度。
- `POST /api/time-study`：固定网格比较 4/8/16 步的密度、增重、结壳比及守恒诊断。研究面板还可选择不确定输入并查看终态分层密度分位数。
- `POST /api/mechanism/check`：以 `{yaml, gas, carrier}` 验证自定义 Cantera 机理。运行时把源文本写入 `config.mechanismYaml`。
- `POST /api/jobs`、`/api/jobs/mesh-study`、`/api/jobs/uncertainty`：提交后台仿真或研究。`GET /api/jobs/{id}?result=true` 读取结果，`DELETE /api/jobs/{id}` 请求中止。默认进程内队列与持久化作业记录不同，重启后不能依赖内存中的任务继续执行。

### 扩展工况和场数据

- 工艺段采用分段准稳态边界，渐变温度在耦合步取样。段前翻转支持对称装填，去积碳按网格表层深度还原初始毡密度，保留骨架和几何。
- 渗透率和扩散率采用沿炉轴和横向的对角倍率。STL 和在线工作台的 STEP 导入采用居中的封闭三角面，在三维网格进行分数体素化。STEP 单位从文件读取，浏览器通过 [occt-import-js](https://github.com/kovacsv/occt-import-js/tree/0.0.23)（LGPL-2.1）转换成毫米。
- VTU 导出使用重采样后的笛卡尔可视化网格，坐标单位为米。网格研究使用原始求解网格。运行记录包含参数哈希、求解器版本、网格档位及标定来源。
- HTML 工程报告保留视口截图，PDF 使用浏览器打印，Word 导出提供可编辑的正文与数据表。
- 在线工作台可在「气氛 → 气相反应机理」导入 Cantera YAML，示例见 [甲烷机理演示](examples/methane_mechanism_demo.yaml)。文件须为单个内联理想气体相，匹配当前前驱体、输运组分及载气。表面沉积沿用内置模型，使用自定义机理的工况需要重新验证。
- 可选三维面对面辐射以体素边界为漫射灰体面，用 48 条余弦加权射线求视角系数，校正互易性和行和后迭代求解辐射度。气腔为透明介质，炉壁按工艺设定温度、进出口按 300 K 处理。多孔毡内部保留原有辐射导热近似。
- 两尺度模式适用于恒定工况下的平板单层或堆叠。反应器只计算初始稳态气场，每块平板以 48 个厚度控制体更新反应、扩散和孔隙率，随后按体积守恒投影到炉体网格。局部模型采用两侧等浓度边界和等效碳源，增密对反应器气场的反馈由双向耦合模式计算。
- 两尺度模式的出口碳通量由初始反应器出口和预制体摄碳的变化估计，保留初始反应器碳平衡差额。内置甲烷机理的被动示踪量计入出口碳量，并不辨识副产物的实际组成。
- 两尺度回放的碳利用率按相邻帧间的实际沉积量与供碳量计算。初始帧及 API 终态汇总使用对应时刻的沉积与供碳速率之比。

---

## 自动化测试

```bash
# 前端类型检查 + 单元测试 + 标准与离线构建
npx tsc --noEmit && npm test && npm run build && npm run build:offline

# 后端完整测试（包含真实求解，可能需要数分钟）
OPENBLAS_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q

# 只复核固定指标、试验模型和守恒回归
OPENBLAS_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1 python -m pytest -q tests/backend/test_fixed_acceptance.py
```
