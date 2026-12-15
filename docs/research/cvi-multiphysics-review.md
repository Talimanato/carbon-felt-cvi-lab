# 碳毡 CVI 多物理场仿真文献调研（第一轮）

> 目的：把当前“示意性沉积模型”升级为有明确物理方程、边界条件和标定来源的仿真架构。本文件只记录已经核对到的证据；未能获得全文的数据不当作已标定参数。

## 1. 对项目方向的直接结论

1. **工业炉不能按单个均匀温度圆筒处理。** Zhou 等（2024）把工业 CVI 炉分为进气区、稳流腔、均流板、炉膛和出气区；炉膛内同时使用自由流 Navier–Stokes、预制体多孔介质 Brinkman 方程、热传导/对流、组分输运和孔隙演化。现版本的“碳毡悬浮在圆筒中央”缺少稳流板、承载料架、支撑柱和底部进气缓冲结构，必须重做炉内几何。
2. **气流、传热、沉积不能再用固定路径分配。** Tang 等（2018）、Kim 等（2021）和 Zhou 等（2024）均采用三维瞬态或全尺寸多物理场模型。局部密度梯度来自速度场、浓度场、温度场、比表面积和渗透率共同演化，而不是预设“第几层/第几环”的权重。
3. **低碳源流速下的炉内流动可按层流处理，但仍可能出现回流区。** 文献常把入口视为充分发展层流；回流和短路应由求解 Navier–Stokes/Brinkman 方程得到，不能手工绘制流线。
4. **等温 CVI 的核心矛盾是反应—扩散竞争。** Starr（1991）、Benzinger/Hüttinger（1998–2000）、Reuge/Vignoles（2002、2005）均指出：高温或高压提高沉积速率，但更容易堵塞孔口；低温低压更均匀但周期很长。Thiele 模数/Weisz 模数和孔口封闭应成为结果解释的一部分。
5. **磁场/涡流不是所有 CVI 炉的通用因素。** 电磁耦合 CVI（E-CVI）通过直接向碳纤维预制体通电，在冷壁炉内形成电磁场和温度梯度；感应加热 CVI 则通过线圈和石墨发热体耦合。普通电阻炉应主要模拟加热管/石墨加热器位置、辐射和导热。程序应把加热方式分成电阻加热、感应加热和直接通电 E-CVI，而不是把磁场作为恒定修正系数。
6. **浏览器端可实现“工程代理模型”，不能承诺替代完整 CFD/FEM。** 可行路线是规则网格有限体积/格子 Boltzmann 的反应器尺度求解 + 碳毡孔隙尺度的有效参数模型。纤维束内部、详细自由基化学和三维电磁 FEM 应留作后续高精度模块或外部求解器接口。

## 2. 文献证据矩阵

| 文献 | 证据级别 | 与本项目相关的可用结论 |
|---|---|---|
| Zhou, Zhan, Liang 等，*Coatings* 2024, “Modeling for the Fabrication Process of a ϕ1185 mm C/C Composite Thermal Insulation Tube in an Isothermal CVI Reactor”, DOI 10.3390/coatings14060756 | 已读全文 | 工业炉五区结构；自由流 N–S、多孔区 Brinkman、热传导/对流、组分输运、孔隙演化耦合；验证用毛毡和碳布预制体，平均密度误差 0.0158/0.0357 g·cm⁻³；温度、压力、流量是敏感因素。 |
| [Tang, Li, Hatakeyama 等，*Chemical Engineering Science* 2018, 176:107–115](https://doi.org/10.1016/j.ces.2017.10.029) | 图 8 读图代理 | Zhou 图 4 引用该工作，不能重复计数。 |
| [Kim 等，*Carbon* 2021, 172:174–188](https://doi.org/10.1016/j.carbon.2020.10.001) | 摘要 | 工业炉三维求解；平均密度有实验对照，不代表逐层实测。 |
| [Li & Deutschmann, *Chemical Engineering Science* 2007, 62:4976–4982](https://doi.org/10.1016/j.ces.2007.01.069) | 书目核对 | 甲烷 CVI 的多步反应和沉积瞬态模型。 |
| [Li, Norinaga, Zhang & Deutschmann, *Composites Science and Technology* 2008, 68:1097–1104](https://doi.org/10.1016/j.compscitech.2007.07.007) | [接收稿](https://hal.science/hal-00498992v1) | 表 1 为机理参数；图 4 实验符号、图 7 左栏实验符号用于跨工况复核，非独立标定来源。 |
| [Coindreau & Vignoles, *Journal of Materials Research* 2005, 20:2328–2339](https://doi.org/10.1557/JMR.2005.0311) | [作者稿](https://hal.science/hal-00407500v1) 表 1 | 区分整件称重换算孔隙率与局部断层图像分割；不同深度取样不能视为增密时间序列。 |
| Reuge, Vignoles, Le Poche & Langlais 2002, “Modelling of pyrocarbon chemical vapor infiltration” | 已读开放全文 | 把丙烷热解分为轻组分（生成光滑层状热解碳）和重组分/PAH（生成粗糙层状热解碳）；用于低 S/V CVD 和高 S/V CVI；温度约 900–1200 °C、压力 0.5–5 kPa、停留时间 0.1–10 s。 |
| Reuge & Vignoles, *Journal of Materials Processing Technology* 2005, 166:15–29 | 文摘/引文核对 | 等压等温 CVI 中反应器控制参数对致密化的影响；强调传输与沉积参数耦合。 |
| Benzinger & Hüttinger, *Carbon* 1999, 37:941–946 | 文摘核对 | 20 mm 厚、初始孔隙率 88% 的碳纤维毡；1100 °C、20 kPa 下纯甲烷或甲烷/氢气；4–6 天后总孔隙率约 14.5–19.9%。氢气可抑制孔口过早封闭。 |
| Benzinger & Hüttinger, *Carbon* 1999, “methane/hydrogen mixtures” | 文摘核对 | 甲烷/氢气混合体系的动力学；支持把氢气作为影响沉积选择性和孔口封闭的变量。 |
| Hu, Schoch & Hüttinger, *Carbon* 2000 | 文摘核对 | 热解碳 CVI 化学与动力学综述/实验，需进一步获取全文后才能采用具体速率常数。 |
| McAllister & Wolf, *Chemical Engineering Science* 1990；*Carbon* 1991；*AIChE Journal* 1993 | 书目核对 | 早期碳基体内热解碳 CVI、多工件反应器模型；适合作为有限体积/多装填件模型的基础。 |
| Starr, MRS Proceedings 1991, “Advances in Modeling of the Chemical Vapor Infiltration Process” | 文摘核对 | 从催化剂理论扩展到含温度/压力梯度的三维有限元；反应—扩散竞争决定速度和均匀性权衡。 |
| Gupte & Tsamopoulos, *Journal of the Electrochemical Society* 1990 | 书目核对 | 强制流动 CVI 的多孔材料输运模型。 |
| Vaidyaraman, Lackey & Agrawal, *Carbon* 1996 | 书目核对 | 强制流动—热梯度 CVI 一维模型；适合校验径向/轴向热梯度版本的极限行为。 |
| Ofori & Sotirchos, *Industrial & Engineering Chemistry Research* 1997 | 书目核对 | 强制流动 CVI 的多维输运效应，说明一维模型不足以处理装填几何。 |
| Vignoles 等 2010, “Modelling Chemical Vapour Infiltration in C/C composites: numerical tools based on µ-CT images” | 已读开放节选 | 需要有效扩散率、渗透率、导热率随致密化演化；大尺度模型中 Thiele 模数用于判断预制体内浓度/密度梯度。 |
| Ramanuj 等，*Journal of the American Ceramic Society* 2021 | 书目核对 | 增材制造预制体的孔解析 CVI 模拟和实验验证；说明孔尺度模型可作为有效参数的标定来源。 |
| Cha 等，*Journal of the American Ceramic Society* 2022 | 书目核对 | 编织预制体在 CVI 过程中的微结构和渗透性能演化。 |
| Guan, Cheng & Zeng, *Journal of the American Ceramic Society* 2013 | 书目核对 | CVI 渗透率预测；用于把孔隙率转换为 Brinkman/Darcy 阻力。 |
| Ramadan 等，MATEC 2015, “Three-Dimensional Heat Transfer Analysis of a TG-CVI Reactor” | 已读全文摘录 | 中心加热体 1323 K，入口 300 K，出口 20 Torr，预制体孔隙率 0.7；用三维 CFD 计算速度和温度并与三点温度测量吻合。 |
| Leutard, Vignoles, Lamouroux & Bernard 2001 | Zhou 引文；题名核对 | 感应加热 CVI 中密度和温度监测，是感应加热耦合的关键参考文献。 |
| Hu 等，*Scientific Reports* 2017, 7:13569 | 已读全文 | E-CVI 通过直接向预制体通电产生电磁场和热梯度；20 h 制备 sandwich C/C-SiC；结论是沉积速率提高来自温度梯度与电磁场共同作用。 |
| Hu 等，*Journal of Materials Science & Technology* 2022, 101:118–128 | 已读文摘 | E-CVI 在 700/750/800/850 °C 初期沉积速率为 8.7/11.5/16.5/22.7 nm/s，表观活化能约 57.9 kJ/mol；数据只适用于直接通电 E-CVI，不可套用到普通等温 CVI。 |
| Cuoci 等，ISCRE 25 论文，“Numerical modeling of reactors for CVI with detailed homogeneous and heterogeneous kinetics” | 已读短文 | 工业建模可采用两步法：先在反应器尺度做稳态 CFD 和详细气相化学，再把边界条件传给每个预制体的致密化求解器；依据是气相停留时间远短于致密化时间。 |

## 3. 文献中的控制方程（项目采用的基准形式）

自由气流区（Zhou 2024 式 1–2）：

[
rac{partial ho mathbf u}{partial t}+
ablacdot(homathbf umathbf u)=
-
abla p+
ablacdotleft[mu(
ablamathbf u+(
ablamathbf u)^T)-rac23mu(
ablacdotmathbf u)mathbf Iight],
qquad rac{partialho}{partial t}+
ablacdot(homathbf u)=0
]

碳毡等多孔区（Zhou 2024 式 3–4）使用 Brinkman/Darcy 阻力，关键参数是孔隙率 (arepsilon_p) 和渗透率 (kappa)。因此项目不能再把碳毡当作透明几何；每个被占据网格必须有随孔隙率演化的流动阻力。

传热基准（Zhou 2024 式 5）：

[
ho C_pleft(rac{partial T}{partial t}+mathbf ucdot
abla Tight)-
ablacdot(k
abla T)=0
]

等温炉一阶模型可把壁面/加热器设为固定温度边界；更真实版本需要加入辐射换热和加热管功率/温度控制。TG-CVI 和 E-CVI 必须保留温度梯度，不能简化为全炉恒温。

组分输运（Zhou 2024 式 6–7）：

[
rac{partial c_i}{partial t}+
ablacdot(-D_i
abla c_i)+mathbf ucdot
abla c_i=R_i
]

多孔区内使用有效扩散率 (D_{i,mathrm{eff}})。致密化孔隙演化（Zhou 2024 式 9–12）：

[
rac{partialarepsilon}{partial t}=-rac{M_C R_C}{ho_C},qquad
rac{partialho}{partial t}=M_C R_C,qquad
R_C=S_v(2K_2c_2+2K_3c_3+6K_4c_4)
]

(S_v) 随孔隙率和纤维半径变化。这个形式可直接映射到浏览器网格求解器；速率常数 (K_i) 必须从 Li/Deutschmann 或用户论文实验进一步标定，不能用任意演示系数冒充。

## 4. 对仿真架构的约束

### 反应器尺度（米级/厘米级）

- 几何：炉壳、进气口、稳流腔、均流板、支撑柱、料架/托盘、碳毡件、加热管或感应线圈、出气口。
- 网格：浏览器首版用 (32^3)–(64^3) 规则网格；局部碳毡有效孔隙介质而非逐纤维建模。
- 流动：层流不可压缩 N–S + Brinkman 阻力；优先用格子 Boltzmann D3Q19 或有限体积 projection 方法。必须输出速度矢量、回流/涡量、流线，而不是粒子装饰动画。
- 热场：固体导热、气体对流、加热器边界；辐射先用有效边界换热近似，后续再升级为离散辐射/视角系数。
- 电磁场：分三类：无电磁（电阻炉）、感应加热（线圈电流/频率、石墨发热体）、直接通电 E-CVI（电极位置、电流密度）。首版至少把几何与边界条件表达出来，不能虚构磁场结果。

### 碳毡孔隙尺度（毫米/微米级有效参数）

- 用孔隙率、初始密度、纤维半径/毡结构估算 (S_v)、渗透率和有效扩散率。
- 沉积使孔隙率下降、渗透率下降、有效扩散率下降，形成孔口封闭。
- 碳毡纤维取向/针刺方向会产生各向异性渗透率；自由排布时方向应随件旋转。
- 若用户有论文实验数据，至少用总增重—时间曲线标定速率常数；若只有端点密度，只能做一阶参数辨识并明确不确定性。

### 时间尺度分离

Cuoci 等的两步法非常适合浏览器：气体流场和组分场按秒级准稳态求解；碳沉积按小时级积分。每次孔隙率显著变化后重算流场/浓度场。这样能避免用秒级步长跑几十小时。

## 5. 几何和交互的真实化要求

1. 碳毡必须受重力支承：底部进气缓冲空间上方有均流板和承载柱；多层装填应由石墨托盘、立柱、垫块或料架支承。悬空件必须在编辑器中被捕捉/吸附到支撑面，除非用户明确放置于另一块碳毡或工装之上。
2. 支撑和工装是流动障碍物/导热固体，不能只是装饰。后续自由排布中所有实体统一做符号距离或体素化，供渲染、碰撞和流场共用。
3. 编辑器应允许快速自由排布：添加圆片、环形毡、矩形毡块、碳管/保温筒、石墨托盘、支柱、垫块、进气导流板、加热管/线圈；拖放、旋转、复制、阵列、对齐和碰撞提示即时反馈。
4. 重计算由用户触发：几何和预览即时更新；流场/热场/电磁/致密化等昂贵计算在点击“运行模拟”后进入 Worker 队列，显示进度、时间步和收敛误差。这样与“交互即时反应”不冲突。

## 6. 尚需第二轮获取全文或实验数据的问题

- Li & Deutschmann 2007 的甲烷多步反应速率常数、氢气抑制项和表面沉积表达式。
- Benzinger/Hüttinger 系列 I–VI 的碳毡动力学参数、孔口封闭判据和氢气效应。
- Leutard 等 2001 感应加热 CVI 的温度/密度监测数据。
- 碳毡渗透率和有效扩散率随孔隙率变化的实验关联式；需要区分针刺毡、碳布和编织预制体。
- 用户论文中的炉型、装炉图、毡密度/厚度、气体流量、温度压力、增重曲线。没有这些，界面必须标明“未标定工程代理模型”。

> 补充专题：关于多层碳毡 ICVI 装填构型（中心导气孔道 + 垫块间隙）、气相停留时间与甲烷热成熟效应、多周期上下翻转工艺，以及旧默认工况为何出现底层局部增密的专项复核，详见 [multi-layer-loading-and-uniformity.md](./multi-layer-loading-and-uniformity.md)。
