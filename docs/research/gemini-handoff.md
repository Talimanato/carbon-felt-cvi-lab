# CVI Lab 研发任务书：从组分收敛到独立实验验证

**接手人：Gemini / 后续研发人员。** 代码基线：[`f14183f`](https://github.com/talimanato/carbon-felt-cvi-lab/commit/f14183f4a3b826abe0a8c863ecc9f5a544f80efe)。从包含该提交的最新 `main` 新建工作分支；记录实际起点 SHA。若已有后续改动，先比较差异，不要回退工作区。本文是后续任务，不是已实现功能清单。

## 1. 可直接交给 Gemini 的首轮指令

> 先读本任务书、README 的“定量可信度边界”和 `docs/research/validation-and-calibration.md`。首轮只做 M0、M1：复现固定基线，为 Python FVM 轴对称和三维组分求解增加**可选择、可诊断、可验证的非线性自适应收敛**。先做固定次数对照，再实现并用真实求解验证。不要调反应倍率、换几何、改实验值、放宽测试、改变默认模型或把试算计入 `CVI-7/1`。交付代码、测试、逐项对照表、未收敛清单和后续建议。首次交付后停下供审查；未经批准不切换默认求解策略，不合并或推送主分支。

**核心问题**：同一工况下，迭代次数本身就能使剖面误差改变一倍。必须先证明数值解稳定，才有资格讨论新的动力学模型。最后要回答的是“能否对未参与开发的不同工况、不同位置和不同炉次作准确预测”，而不是“能否拟合现有几个测点”。

## 2. 已交付的能力与不可越过的边界

| 证据 | 已有结果 | 不支持的结论 |
|---|---|---|
| 固定 `CVI-7/1` | Benzinger 3、Tang 1、Li 2006 3，共 7 个单件代理案例。名义模型平均增密误差 9.14%，最差端点 20.36%，最差径向 RMSE 0.2852 g/cm³，最大累计碳差 0.547% | 通过回归不等于达到全部工程指标 |
| 表面模型试算 | `hydrogenSiteSaturation` 的 `false` 是名义模型，`true` 是入口氢双位点，`"local"` 是局部温氢。局部模型旧径向 RMSE 0.0468 g/cm³ | 仅 3 个工况、6 个开发测点，不能宣称模型具有 0.05 的普适精度 |
| Li 2008 跨工况 | 7.1% / 14.2% 两种初始纤维体积分数；11 个非初始均密度读数和 28 个切片读数；5 种边界可复算 | 39 个读数不是 39 次独立实验；同研究体系，不是独立实验室盲测 |
| 三维装料 | 7 排布 × 3 网格，默认组合最大体积偏差 0.117%；已有 35 次正向计算 | 体积准确不等于密度准确。规则料架加密网格最大同层差仍为 0.0450 g/cm³ |
| 外部来源和实炉流程 | 13 条补充实验/专利记录、3 条微结构记录；有按炉次划分的标定/盲测流程 | 补充记录不计分，`examples/furnace-campaign.synthetic.json` 仅是合成格式示例。仓库没有独立工业炉认证数据 |

**冻结评估规则**：名义模型，完整 7 例，`standard`，4 宏步，默认固定迭代，所有倍率为 1，不拟合。七案例平均增密误差、最大端点、最差径向 RMSE、最大累计碳差的既有工程线依次为 10%、10%、0.10 g/cm³、1%；进阶线为 5%、5%、0.05 g/cm³、0.1%。工程线不是回归断言，不能靠删除失败案例、改分母、补缺失值或放宽测试变绿。新策略必须另列，若以后替换协议，需明确版本并保留旧协议可复算。

## 3. M0：环境、阅读路径和基线复算

### 3.1 环境

在仓库根目录执行，推荐 Python 3.12、Node.js 22，依赖以仓库和 [CI](../../.github/workflows/ci.yml) 为准。在新工作区使用 `npm ci`。所有运行记录至少写明 SHA、Python/Node、NumPy/SciPy、CPU/线程数、网格、宏步、组分迭代策略、参数与耗时。输出放在仓库外，不提交数据库、完整场文件、论文 PDF、凭据或未脱敏炉次记录。

```bash
git status -sb
git rev-parse HEAD
python -m venv .venv
. .venv/bin/activate
python -m pip install -r backend/requirements.txt
npm ci
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CVI_BENCHMARK_SERIAL=1
export RUN_DIR="$(mktemp -d)"
python -m pytest -q tests/backend/test_fixed_acceptance.py tests/backend/test_li2008.py
```

### 3.2 代码地图

| 文件（相对仓库根目录） | 从哪里读、重点核查什么 |
|---|---|
| `backend/cvi_sim/solver_species.py` | `SpeciesResult`、`_species_iterations`、`solve_species_2d/3d`、`_surface_terms`、`_mechanism_iteration`、`_byproduct_carbon`。区分线性残差、组分外迭代和末次反应源项 |
| `backend/cvi_sim/solver_coupled.py` | `run_simulation` 的流热外循环、组分求解、宏步内沉积子步、`residualHistory`、`numericalAudit`；不要混用三类迭代 |
| `backend/cvi_sim/config.py`、`runtime.py`、`process.py` | 配置校验、`make_cache_key`、工艺段切换、取消和缓存；确保不同求解策略永不共用旧结果 |
| `backend/cvi_sim/benchmarks.py`、`li2008.py`、`acceptance.py` | `BenchmarkRunRequest`、`_li2008_reactor`、`run_li2008_transfer`、`_profile`、`fixed_scorecard`。实验符号、代理条件与固定评分分离 |
| `backend/cvi_sim/geometry.py`、`solver_flow.py`、`solver_thermal.py`、`materials.py` | 开口掩膜与面积、真实面通量、等温对照、微结构和扩散。M1 只核查，不同时改物理假设 |
| `backend/app.py`、`src/model.ts`、`src/ui/studies.ts`、`src/ui/acceptance.ts` | API、序列化、可信度面板、JSON 导出。浏览器离线核不是 Python FVM |
| `tests/backend/`、`tests/acceptance.test.ts`、`examples/layout_audit.py` | 固定回归、真实前向算例、三维体积与分层核算、前端展示 |

### 3.3 最小复算脚本

以下直接调用现有后端，不经过浏览器或缓存。首轮先跑下列 8 个组合（各含两种初始体积分数），再补齐[完整边界矩阵](validation-and-calibration.md#li-2008-轴向差与边界敏感性)。不要将 `min_iterations=3` 理解为强制所有模型迭代 3 次，局部模型有 8 次下限。

```bash
python - <<'PY'
import json, os
from pathlib import Path
from backend.cvi_sim.benchmarks import (
    BenchmarkRunRequest, run_li2008_transfer, run_quantitative_benchmarks,
)

out = Path(os.environ["RUN_DIR"])
fixed = run_quantitative_benchmarks(BenchmarkRunRequest(includeFlowSensitivity=False))
assert fixed["scorecard"]["protocol"] == "CVI-7/1"
(out / "fixed.json").write_text(json.dumps(fixed, allow_nan=False))
for boundary in ("proxy", "sealed-2mm"):
    for model, counts in ((False, (3, 8, 16)), ("local", (8,))):
        for count in counts:
            run = run_li2008_transfer("standard", model, steps=8,
                                      boundary=boundary, min_iterations=count)
            name = f"{boundary}-{model}-{count}"
            (out / f"{name}.json").write_text(json.dumps(run, allow_nan=False))
            low, high = run["cases"]
            print(name, low["speciesIterations"],
                  *(round(g["rmseGcm3"], 4) for g in (low["curve"], high["curve"], *low["profiles"])),
                  *(round(g["topMinusBottom"]["predictedGcm3"], 4) for g in low["profiles"]),
                  high["audit"]["carbonImbalancePct"])
PY
python -m examples.layout_audit --grid standard --model local --layout rack
```

**核对锚点**（标准网格，8 宏步；下表的迭代数是每个宏步中的组分迭代数；密度单位 g/cm³）：

| 边界 / 模型 / 迭代 | 7.1% 曲线 RMSE | 14.2% 曲线 RMSE | 30 h 剖面 RMSE | 90 h 剖面 RMSE | Δ30 | Δ90 |
|---|---:|---:|---:|---:|---:|---:|
| 原炉膛 / 局部 / 8 | 0.1992 | 0.0708 | 0.1971 | 0.0844 | −0.1329 | −0.1775 |
| 封端 2 mm 等速 / 名义 / 3 | 0.0769 | 0.2722 | 0.2166 | 0.1501 | +0.3170 | +0.0433 |
| 封端 2 mm 等速 / 名义 / 8 | 0.0831 | 0.1475 | 0.1038 | 0.1214 | +0.2720 | +0.0891 |
| 封端 2 mm 等速 / 名义 / 16 | 0.0822 | 0.1508 | 0.1041 | 0.1218 | +0.2722 | +0.0887 |
| 封端 2 mm 等速 / 局部 / 8 | 0.2707 | 0.0910 | 0.2453 | 0.1663 | +0.0214 | −0.0383 |

Δ 是第 4 段四点均值减第 1 段四点均值；实验 Δ30 = +0.0835、Δ90 = −0.0120。保留有符号深度和 30 h 第 2 段缺失。不得翻坐标、取绝对值或插补缺失符号。局部模型在同一个封端 2 mm 网格保持 0.846 SLM 时，Δ30 = −0.0710；保持 0.45 m/s 时仅 0.3159 SLM，方向反转但绝对密度更差。**不得按误差最小值倒选真实入口。**

M0 通过条件：能定位并解释以上数据，固定回归通过。超出舍入/平台差异先查版本、工况、单位、实际迭代次数及求解模式；不要把待解释差异当作新基线。若运行时间受限，先交最小矩阵和缺失清单。

## 4. M1（首个实现任务）：非线性自适应收敛

### 4.1 需解决的具体问题

现有组分循环按固定次数退出，线性系统的 `relative_residual(Ax,b)` 很小不代表下一轮氢抑制、气相源项或沉积速率已稳定。`diagnostics.converged` 当前主要根据流量不平衡判断，不能用来证明组分收敛。`cases[].speciesIterations` 取最后一个宏步，改成自适应后不能用这个数字代表全过程。

### 4.2 实现顺序

1. **只加观测，不动解。** 2D、3D 共享一个外迭代判据及统计结构。每次完整更新后记录各活跃组分场变化、沉积变化、最差项及线性残差。先用固定迭代模式验证观测本身不改变任何最终值。不要把完整数组逐轮塞入 JSON。
2. **显式 opt-in。** 保留默认固定模式及已有 `3/8/16` 复算路径。自适应先限 Python FVM 试算，参数有上下限，最大迭代必须有限。若增加 API 字段，做 Pydantic 校验、前端类型和兼容性处理；不得把自适应试算送进固定评分或静默回退。检查缓存键、配置导入导出、重复运行一致性和中止响应。
3. **定义收敛。** 推荐先按各组分分别算 `max_active(|new-old| / (atol_i + rtol_i × max(|new|,|old|)))`。活跃域去掉不透气固体，保留气相和碳毡；浓度绝对容差用 mol/m³，沉积率容差用相应物理单位。另监视有沉积的局部场和体积积分，防止总量抵消。建议初始试验 `rtol=1e-3`、至少连续两轮满足，绝对容差用近零和示踪算例定标并记录。不是固定验收常数，按高迭代参考验证，不能按文献误差调停止条件。
4. **保证守恒。** 使用与最终气相消耗相同的表面线性化计算固相增量，不要在退出后单独重算抑制因子。被动副产物只在最终状态求解，不参与反应反馈；`byproductOutletG` 已包含在 `outletG` 中。分开报告瞬时气相碳差与宏步累计碳差，禁止用全局缺口反推副产物、给浓度或密度整体缩放。若使用欠松弛，必须检查未松弛不动点残差，不能用小松弛系数制造收敛。
5. **严格处理失败。** 上限耗尽、振荡、发散、非有限、无反应、跳过求解和用户取消必须可区分。无反应不能除零；上限耗尽不能当作成功。对自定义机理、丙烷、两尺度冻结步、分段换气逐一声明支持情况；不支持就明确拒绝或标记未评估。不要沿用上一段的收敛标记。
6. **输出可核查。** 保留原始 `residualHistory` 和 `numericalAudit` 含义。建议追加每宏步 `{timeHours, mode, iterations, converged, stopReason, worstSpecies, updateNorm, depositionChange}`，另给最大/总迭代数、失败步及首个失败时刻。缺失用 `null`，不得输出 NaN/Infinity。前端“可信度”和 JSON 须能看出数值失败，避免只显示漂亮的实验误差。

### 4.3 测试与交付门槛

| 检查 | 最低要求 |
|---|---|
| 兼容性 | 原七例三种模型回归、旧 JSON、固定迭代、离线构建均不退化；新试算不生成 `CVI-7/1` 通过标记 |
| 判据单测 | 稳定、零浓度、痕量、局部未收敛但总量抵消、交替振荡、强制达到上限、非有限、取消；2D/3D 同规则 |
| 真实 FVM | Li 两种体积分数 × 五边界 × 名义/局部；另测添加氢、惰性/零时间、分段换气、3D 规则料架及薄壁筒。冒烟用快速网格，正式表格用标准网格 |
| 参考解 | 先比固定 8/16；若差异仍大，另建离线高迭代参考，逐次加倍并检验稳定性。不要把 16 次天然视为真值。参考不稳定时标记“未定”，不得算通过 |
| 建议首轮数值目标 | 同一网格/时间步、对稳定参考解：非零终态增重相对差 ≤0.5%，逐测点/层密度最大绝对差 ≤0.005 g/cm³。零增重用绝对质量差；固体库存差 <10⁻⁶ g。碳差 >1% 必须显式报警，≤0.1% 为进阶目标。逐例列出例外，不用均值掩盖 |
| 性能 | 同机同线程报告固定 3/8/16、自适应的壁钟时间、总迭代和失败率；至少代表性快慢各一例，重复 3 次取中位数。保留原有耗时测试，不为通过而改超时 |

这些是**下一版候选策略的目标**，不是当前成绩。若部分工况不达标，保留试算开关、可重复失败用例和原因分析，不为宣称完成而切换默认策略。

## 5. M1 审查通过后再做的工作

| 顺序 | 工作内容 | 交付物与判断标准 |
|---|---|---|
| M2 / P0 边界一致性 | 分开核对名义环隙、网格自由面积、实际入口温度、热态等效速度、标准体积流量和入口摩尔通量。测试底/顶/侧进气、遮挡、堵塞、变温、加氢及三档网格 | 面积分和解析通量对照表；明确 `SLM` 基准 273.15 K / 101.325 kPa。给定流量与给定速度不得同时强制。同一 2 mm 封端网格一次只变一个量。保留历史 `proxy` |
| M3 / P0 微结构与反应 | 固定数值策略和边界，先比较两种纤维体积分数下的比表面积、开孔率、孔径与扩散，再研究氢抑制及 C₂H₄/C₂H₂/芳香族路径。一次只换一个假设 | 参数来源、量纲、适用窗口、消融与负结果；均密度曲线和两个时刻剖面分别报 RMSE、最大偏差、Δ 及逐点残差。目标各组 ≤0.05 g/cm³，不为纤维分数、时刻或高度单设倍率 |
| M4 / P1 三维网格 | 复跑 35 组布局矩阵，先查 `rack` / `staggered` 支撑遮挡、薄通道和混合单元，再查 `tube` 壁厚和内外供气；不能再用整体体积修正代替局部离散 | 默认 21 组合体积误差保持 ≤0.12%；标准→精细增重相对变化目标 ≤2%，同层密度最大差 ≤0.01 g/cm³。按物理层和工件配对，单件剖面不能替代多件盲测 |
| M5 / P1 独立 GT | 资料搜集可并行，入库、拟合、盲测严格隔离。先取得一个非 Li 体系、边界完整的可重算案例，再扩量 | 建立来源清单和逐点提取记录。长期目标 ≥30 可复现工况、≥100 空间读数、≥3 组多层完整炉次、≥3 组大筒、≥10 独立工业盲测炉次。没有实测就列缺口，禁止凑数 |

### 文献与实测数据要求

优先国际同行评审原始实验、公开原始数据和作者接收稿，不以中文综述或单一研究团队作为主要证据。先读原文实验段、表注和图注，再用 DOI 核对引用链。以下是检索起点，不代表全部有独立可用 GT：

- 反应与入口：[Zhang、Hu、Hüttinger，Carbon 2002](https://doi.org/10.1016/S0008-6223(02)00206-3)、[Li & Deutschmann，CES 2007](https://doi.org/10.1016/j.ces.2007.01.069)、[Li 等，CST 2008](https://doi.org/10.1016/j.compscitech.2007.07.007)。同体系资料优先还原边界，不重复计算独立性。
- 微结构：[Coindreau & Vignoles，JMR 2005](https://doi.org/10.1557/JMR.2005.0311)。局部 CT 孔隙率不能直接替代整体开孔率，灰度不能无标定转密度。
- 工业尺度：[Kim 等，Carbon 2021](https://doi.org/10.1016/j.carbon.2020.10.001)。织物/毡复合层次不等于逐件叠放。Zhou 2024 图 4 复用 Tang 2018，不能新增一批 GT。

每条证据至少保留 `sourceId`、DOI/版本/页图、实验室、炉次与试样 ID、材料和尺寸、工装与坐标、气体分压和流量基准、温压历程、测量方法/单位/不确定度、是否数字化、缺失项、重复来源及用途（开发/验证/盲测/仅背景）。区分模拟线与实验符号。按完整炉次、关联试样和重复发表分组留出；接触盲测结果后再调参即转为开发集，必须另找留出数据。

## 6. 验收命令和交付模板

```bash
python -m pytest -q tests/backend/test_fixed_acceptance.py tests/backend/test_li2008.py \
  tests/backend/test_benchmarks_and_geometry.py tests/backend/test_3d_volume.py \
  tests/backend/test_layout_audit.py
pytest -v
npx tsc --noEmit
npm test
npm run build
npm run build:offline
git diff --check
```

执行 [CI](../../.github/workflows/ci.yml) 的独立 V&V 命令。联调时启动 `python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000` 与 `npm run dev`。在桌面和手机宽度下打开「结果 → 可信度」，核查默认验收、试算、失败状态、切换边界与 JSON 导出。`POST /api/validation/run` 的现有示例：

```json
{"includeLi2008":true,"li2008Boundary":"sealed-2mm","li2008MinIterations":8,"gridResolution":"standard","macroSteps":4,"includeFlowSensitivity":false,"hydrogenSiteSaturation":"local"}
```

最后以中文提交以下内容，附小型机器可读摘要和一条复跑命令，原始大型输出留在本地：

1. **结论**：是否建议启用，哪些工况仍不适用；明确区分数值收敛、实验精度、独立盲测。
2. **变更**：提交 SHA、文件、接口兼容性、默认行为、切回固定模式的方法。
3. **矩阵**：每行列出模型、边界、体积分数、网格/宏步、策略、实际迭代、退出原因、四组适用误差、Δ、碳差、库存、耗时；缺失值写 `null`。
4. **验证**：运行与未运行的命令、环境、失败和首次失败后的复测结果。指出精度改善是否以其他指标退化为代价。
5. **待决策项**：下一里程碑、还需用户提供的工装尺寸或实测数据；没有证据的结论保持未定。
