# CVI Lab · 碳毡多物理场增密实验室

面向 C/C 复合材料碳毡化学气相渗透（Chemical Vapor Infiltration, CVI）工艺探索与机理仿真的生产级三维实验工作台，集成了 Python SciPy 有限体积法（FVM）多物理场双向耦合后端、Three.js 交互式三维物理场视口以及单文件离线降级模式。

## 核心能力

- **全物理场双向强耦合求解后端 (`backend/cvi_sim`)**
  - **流场 (`solver_flow.py`)**：2D 轴对称或全三维交错网格（MAC FVM）求解变物性 Navier–Stokes–Brinkman + Boussinesq 自然对流，结合 Kozeny–Carman 渗透率演化。
  - **热场 (`solver_thermal.py`)**：全隐式 $2N\times 2N$ Newton 耦合求解能量方程与 P1 辐射传输方程，覆盖电阻加热管、感应耦合外热壁与 E-CVI 内热外冷反梯度。
  - **电磁场 (`solver_em.py`)**：复矢量磁位 Helmholtz 方程求解高频感应线圈涡流与趋肤效应；三维/轴对称直流电势 $\nabla\cdot(\sigma_{\mathrm{eff}}\nabla\varphi)=0$ 求解 E-CVI 电流密度与焦耳热。
  - **4 组分沉积与微结构 (`solver_species.py`, `materials.py`)**：求解前驱体（$\mathrm{CH_4}/\mathrm{C_3H_8}$）、$\mathrm{C_2}$ 中间体、PAH 芳烃及副产 $\mathrm{H_2}$ 抑制，结合重叠圆柱比表面积 $S_v(\varepsilon)$、Thiele 模数 $\Phi$ 与闭孔阈值 $\varepsilon_c=0.06$。
- **三维可视化与工程工具 (`src/scene.ts`, `src/workbench.ts`)**
  - **7 大物理场视图**：密度、孔隙率、热场、相对表压 $\Delta P$、组分 / Thiele $\Phi$、电磁（$|B|$ / $|J|$ / $Q_{\mathrm{em}}$）与流场 $|u|$。
  - **实时三维点探针**：悬停任意切片平面或碳毡表面即可读取三维坐标 $(x,y,z)$ 与多物理场局部数值；支持等轴/正视/俯视/侧视预设视角、`XY`/`ZY`/`XZ` 自由切片、剖切模式、气动羽流颗粒与热电偶探针显示。
  - **5 套工业工艺配方模板**：一键切换标准甲烷电阻炉、高频感应、直接通电 E-CVI、低结壳丙烷中心气道与三维料架侧向流。
  - **流式参数扫描与 Pareto 寻优**：SSE 实时推送扫描进度与可随时中止的耦合任务，自动标出兼顾高密度、高均匀性与低结壳比的推荐工艺点。
  - **工程报告与数据导出**：支持独立可打印 HTML 工程仿真报告（含 3D 截图、KPI、分层与探针表）、CSV 时序表、JSON 工况导入导出与高清 PNG 截图。
- **直立圆筒工业件 3D 装填**：新增 `竖直圆筒` 布局和“直立圆筒工业炉 (全3D)”预设，可表示 Zhou 2024 类薄壁圆筒碳毡/保温筒，底部进气沿内孔上升并向径向筒壁渗透；纤维半径 `fiberRadiusUm` 会同时改变比表面积、渗透率与有效扩散。
- **论文/实验数据标定与交叉验证**：结果面板可粘贴增重、相对增重或平均密度数据，反演单一表面沉积动力学系数 `kineticScale`；“运行文献交叉验证”会用 Benzinger 1999 三个端点要求同一共享系数同时成立，`GET /api/validation/benchmarks` 提供已核对文献包络与几何边界。
- **生产级后端特性 (`backend/app.py`, `backend/cvi_sim/runtime.py`)**
  - 有界线程池并发限流、客户端断开/AbortSignal 协同取消、SHA-256 内容寻址线程安全 LRU 缓存、SSE 旁路选择性 GZip 压缩、`X-Request-ID` 链路日志与安全响应头、`/api/health` 与 `/api/metrics` 遥测接口。

---

## 定量可信度边界

CVI Lab 是工程代理模型，不应把未标定的绝对增重/密度直接当作实验真值。`kineticScale = 1` 是文献启发的名义动力学而非普适常数；严格论文复现必须输入论文几何、工艺和增重/密度数据，先执行 `/api/calibrate` 或结果面板“标定”页，再用更高网格做正向验证。当前跨论文 fast 网格代理验证已扩展到 Benzinger 三个端点、Tang 0–120 h 瞬态曲线和 Li/Norinaga/Deutschmann 三组氢气分压空间密度验证；在默认氢气抑制系数下连续共享标定系数约 0.153×、七案例平均误差约 8.9%、留一独立验证约 10.9%，Tang 数字化瞬态曲线平均误差约 6.3%。氢气抑制系数敏感性显示 0.5× 可进一步把平均误差降到约 7.6%，但 Li 径向分布仍暴露模型“外部略致密”与实验加氢后“内部更致密”的机理差距；几何/流量也仍有代理边界，因此只说明时间尺度可工程比较，不证明严格原始实验复现。自动模式现在会保留离散支撑柱、开孔格栅托盘和加热管的真 3D 效应；详细流程、误差分级和文献边界见 [docs/research/validation-and-calibration.md](docs/research/validation-and-calibration.md)。

## 快速启动

### 1. 本地开发 / 单源部署（推荐）

需要 Node.js 22+ 与 Python 3.11+。

```bash
# 安装依赖并构建静态前端
npm ci
npm run build

# 安装后端依赖并启动单源 FastAPI 服务
pip install -r backend/requirements.txt
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

打开 `http://localhost:8000/` 即可使用完整前后端多物理场工作台；开发前端热更新时可并行运行 `npm run dev`（`vite.config.ts` 已自动将 `/api` 代理至 `127.0.0.1:8000`）。

若本机网格研究因 BLAS 线程争用而耗时过长，可用 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uvicorn backend.app:app --host 0.0.0.0 --port 8000` 重启服务，再运行研究。

### 2. Docker Compose 生产部署

```bash
docker compose up --build -d
```

服务监听端口 `8000`，内置非 root 容器用户与 `/api/health` 健康检查。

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
- `POST /api/mechanism/check`：以 `{yaml, gas, carrier}` 验证自定义 Cantera 机理。运行时把源文本写入 `config.mechanismYaml`。
- `POST /api/jobs`、`/api/jobs/mesh-study`、`/api/jobs/uncertainty`：提交后台仿真或研究。`GET /api/jobs/{id}?result=true` 读取结果，`DELETE /api/jobs/{id}` 请求中止。队列属于单个后端进程，保留最近四次结束的作业，最长 30 分钟。工作台刷新后会续接后台仿真，服务重启会清空队列。

### 扩展工况和场数据

- 工艺段采用分段准稳态边界，渐变温度在耦合步取样。段前翻转支持对称装填，去积碳按网格表层深度还原初始毡密度，保留骨架和几何。
- 渗透率和扩散率采用沿炉轴和横向的对角倍率。STL 和在线工作台的 STEP 导入采用居中的封闭三角面，在三维网格进行分数体素化。STEP 单位从文件读取，浏览器通过 [occt-import-js](https://github.com/kovacsv/occt-import-js/tree/0.0.23)（LGPL-2.1）转换成毫米。
- VTU 导出使用重采样后的笛卡尔可视化网格，坐标单位为米。网格研究使用原始求解网格。运行记录包含参数哈希、求解器版本、网格档位及标定来源。
- HTML 工程报告保留视口截图，PDF 使用浏览器打印，Word 导出提供可编辑的正文与数据表。
- 在线工作台可在「气氛 → 气相反应机理」导入 Cantera YAML，示例见 [甲烷机理演示](examples/methane_mechanism_demo.yaml)。文件须为单个内联理想气体相，匹配当前前驱体、输运组分及载气。表面沉积沿用内置模型，使用自定义机理的工况需要重新验证。
- 可选三维面对面辐射以体素边界为漫射灰体面，用 48 条余弦加权射线求视角系数，校正互易性和行和后迭代求解辐射度。气腔为透明介质，炉壁按工艺设定温度、进出口按 300 K 处理。多孔毡内部保留原有辐射导热近似。
- 两尺度模式适用于恒定工况下的平板单层或堆叠。反应器只计算初始稳态气场，每块平板以 48 个厚度控制体更新反应、扩散和孔隙率，随后按体积守恒投影到炉体网格。局部模型采用两侧等浓度边界和等效碳源，增密对反应器气场的反馈由双向耦合模式计算。
- 两尺度模式的出口碳通量由初始反应器出口和预制体摄碳的变化估计。输出保留初始反应器碳平衡差额，内置缩减机理未追踪部分气相产物，差额也包含这些产物的碳。
- 两尺度回放的碳利用率按相邻帧间的实际沉积量与供碳量计算。初始帧及 API 终态汇总使用对应时刻的沉积与供碳速率之比。

---

## 自动化测试

```bash
# 前端类型检查 + 单元测试 + 标准与离线构建
npx tsc --noEmit && npm test && npm run build && npm run build:offline

# 后端物理场与生产 API 单元测试
pytest -v
```
