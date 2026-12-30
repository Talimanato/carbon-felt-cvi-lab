"""Cache-preserving Copy-on-Write bilingual localization (zh-CN / en) for CVI backend APIs.

Design invariants:
  1. Default locale is always 'zh-CN' when no explicit locale, query param, or Accept-Language
     is provided (100% backwards-compatible with all existing tests and clients).
  2. Locale NEVER enters Config or make_cache_key() — cached FVM dicts stay canonical zh-CN
     with additive structured codes, and localize_response_payload() uses pure Copy-on-Write
     structural sharing (never mutating input dicts/lists, never copying base64 field arrays).
  3. sensors[].label and sensors[].id are NEVER localized (kept canonical for frontend
     formatSensorLabel and stable spatialSelection IDs).
"""
from __future__ import annotations

import re
from typing import Any, Literal, Mapping, Optional

Locale = Literal["zh-CN", "en"]
DEFAULT_LOCALE: Locale = "zh-CN"


def normalize_locale(raw: Optional[str]) -> Optional[Locale]:
    """Normalize 'en', 'en-US', 'zh', 'zh-CN', 'zh-Hans' -> 'en' | 'zh-CN' | None."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower().replace("_", "-")
    if not cleaned:
        return None
    if cleaned == "en" or cleaned.startswith("en-"):
        return "en"
    if cleaned == "zh" or cleaned.startswith("zh-"):
        return "zh-CN"
    return None


def parse_accept_language(header: Optional[str]) -> Locale:
    """RFC 9110 quality-weighted Accept-Language parser; defaults to 'zh-CN' if absent/unmatched."""
    if not header or not isinstance(header, str):
        return DEFAULT_LOCALE
    weighted: list[tuple[float, int, Locale]] = []
    for idx, part in enumerate(header.split(",")):
        token = part.strip()
        if not token:
            continue
        segments = [seg.strip() for seg in token.split(";")]
        lang = segments[0]
        if lang == "*":
            continue
        loc = normalize_locale(lang)
        if loc is None:
            continue
        q = 1.0
        for param in segments[1:]:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:].strip())
                except ValueError:
                    q = 0.0
                break
        if q <= 0.0:
            continue
        weighted.append((min(q, 1.0), idx, loc))
    if not weighted:
        return DEFAULT_LOCALE
    weighted.sort(key=lambda item: (-item[0], item[1]))
    return weighted[0][2]


def resolve_request_locale(
    request: Any,
    explicit_locale: Optional[str] = None,
) -> Locale:
    """Priority: explicit_locale (body) > query (?locale= / ?lang=) > Accept-Language > 'zh-CN'."""
    norm = normalize_locale(explicit_locale)
    if norm is not None:
        return norm
    query_params = getattr(request, "query_params", None)
    if query_params is not None:
        for key in ("locale", "lang"):
            q_loc = normalize_locale(query_params.get(key))
            if q_loc is not None:
                return q_loc
    headers = getattr(request, "headers", None)
    if headers is not None:
        return parse_accept_language(headers.get("accept-language"))
    return DEFAULT_LOCALE


def resolve_scope_locale(scope: Mapping[str, Any]) -> Locale:
    """Lightweight ASGI-scope locale resolver (query ?locale=/?lang= > Accept-Language > 'zh-CN')."""
    raw_qs = scope.get("query_string") or b""
    if raw_qs:
        try:
            qs = raw_qs.decode("latin-1")
            for pair in qs.split("&"):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    if k in ("locale", "lang"):
                        q_loc = normalize_locale(v)
                        if q_loc is not None:
                            return q_loc
        except Exception:
            pass
    for k, v in scope.get("headers") or ():
        if k.lower() == b"accept-language":
            return parse_accept_language(v.decode("latin-1", errors="ignore"))
    return DEFAULT_LOCALE


# ---------------------------------------------------------------------------
# 1. Error & Exception Message Localization (zh-CN -> en)
# ---------------------------------------------------------------------------

_WRAPPER_PREFIX_EN: tuple[tuple[str, str], ...] = (
    ("服务器内部异常: ", "Internal server error: "),
    ("仿真计算异常: ", "Simulation error: "),
    ("独立盲测验证异常: ", "Independent blind validation error: "),
    ("文献交叉验证异常: ", "Literature cross-validation error: "),
    ("实验数据标定异常: ", "Experimental calibration error: "),
    ("参数扫描计算异常: ", "Parameter sweep error: "),
    ("读取云端结果文件失败: ", "Failed to read cloud result artifact: "),
    ("后台队列投递失败: ", "Failed to enqueue background job: "),
    ("不支持的后台任务类型: ", "Unsupported background job type: "),
    ("未知文献基准: ", "Unknown literature benchmark case(s): "),
    ("未知 sealed-2mm 消融算例: ", "Unknown sealed-2mm ablation case(s): "),
    ("未知 M3 消融预设: ", "Unknown M3 ablation preset(s): "),
    ("未知盲测网格分辨率: ", "Unknown blind validation grid resolution: "),
    ("未知盲测数据集: ", "Unknown blind validation dataset(s): "),
    ("未知冻结模型预设: ", "Unknown frozen model preset(s): "),
    ("不支持的场量: ", "Unsupported field quantity: "),
    ("炉次数据格式校验失败：", "Campaign schema validation failed: "),
    ("训练与盲测炉次存在重复试样编号（数据泄漏）: ", "Cross-split specimen leakage detected between training and holdout runs: "),
    ("训练与盲测炉次存在重复试样编号（数据泄漏）：", "Cross-split specimen leakage detected between training and holdout runs: "),
    ("训练与盲测炉次存在重复炉批号（数据泄漏）: ", "Cross-split furnace batch leakage detected between training and holdout runs: "),
    ("训练与盲测炉次存在重复炉批号（数据泄漏）：", "Cross-split furnace batch leakage detected between training and holdout runs: "),
    ("训练与盲测炉次存在完全相同的工况与观测指纹（数据泄漏）: ", "Identical (config, points, finalLayerDensities) fingerprint across training and holdout splits: "),
    ("训练与盲测炉次存在重复编号（忽略大小写与空白）：", "Duplicate runId (case/whitespace-insensitive) across splits: "),
    ("原始 JSON 的 config 省略了显式几何/工艺字段并回退到 Config() 默认值：", "Raw config omits explicit geometry/process fields and falls back to Config() defaults: "),
    ("缺少工业入库必需的溯源元数据：", "Missing required campaign provenance metadata: "),
)

_EXACT_ERRORS_EN: dict[str, str] = {
    # app.py
    "服务器内部异常，请稍后重试": "Internal server error; please retry shortly",
    "请求参数校验失败": "Request validation failed",
    "Google 登录已取消或被拒绝": "Google sign-in was cancelled or denied",
    "后端研究队列已满，请稍后重试": "Backend study queue is full; please retry shortly",
    "后台作业队列已满": "Background job queue is full",
    "您当前已有正在运行的后台任务，请等待完成或中止后再提交": "You already have a running background job; wait for completion or cancel it before submitting",
    "请先登录后查看后台作业": "Please sign in before viewing background jobs",
    "作业已过期或不存在": "Job has expired or does not exist",
    "无权访问其他用户的仿真任务": "Not authorized to access another user's simulation job",
    "无权中止其他用户的仿真任务": "Not authorized to cancel another user's simulation job",
    "后端仿真队列已满，请稍后重试或减少并发请求": "Backend simulation queue is full; retry shortly or reduce concurrent requests",
    "后端验证队列已满，请稍后重试": "Backend validation queue is full; please retry shortly",
    "后端标定队列已满，请稍后重试": "Backend calibration queue is full; please retry shortly",
    "后端仿真队列已满，请稍后重试": "Backend simulation queue is full; please retry shortly",
    "炉次记录不存在": "Furnace run record not found",
    "请先使用 Google 账号登录后查看任务列表": "Please sign in with Google before listing jobs",
    # auth.py & security.py
    "服务端尚未配置 Google OAuth 凭据 (GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET)": "Google OAuth credentials (GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET) are not configured on the server",
    "服务端尚未配置 Google OAuth": "Google OAuth is not configured on the server",
    "登录会话已过期，请重新点击 Google 登录": "Sign-in session expired; please click Sign in with Google again",
    "OAuth state 校验失败，请重新登录": "OAuth state verification failed; please sign in again",
    "无法连接 Google 认证服务，请稍后重试": "Unable to reach Google authentication service; please retry shortly",
    "Google 未返回有效的身份令牌 (id_token)": "Google did not return a valid identity token (id_token)",
    "Google 身份令牌验签失败": "Google identity token verification failed",
    "Google 身份令牌受众 (aud) 不匹配": "Google identity token audience (aud) mismatch",
    "请使用已验证邮箱的 Google 账号登录": "Please sign in with a Google account that has a verified email address",
    "Google 登录随机数 (nonce) 校验失败": "Google sign-in nonce verification failed",
    "Google 用户信息不完整": "Incomplete Google user profile information",
    "请先使用 Google 账号登录后再提交仿真计算": "Please sign in with Google before submitting simulations",
    "需要管理员登录或有效认证凭据才能访问此接口": "Administrator sign-in or valid authentication credentials required for this endpoint",
    "权限不足：需要 admin 角色": "Insufficient permissions: admin role required",
    "请求过于频繁，请稍候 1 分钟后再试": "Rate limit exceeded; please wait 1 minute and try again",
    "缺少认证凭据 (Authorization: Bearer <token> 或 X-API-Key)": "Missing authentication credentials (Authorization: Bearer <token> or X-API-Key)",
    "认证凭据无效": "Invalid authentication credentials",
    # config.py
    "测点名称须为 1–24 个可显示字符": "Sensor label must be 1–24 printable characters",
    "给定标准流量 (flow) 与给定入口速度 (inletVelocityMs) 不得同时强制指定；velocity 模式请省略 flow 或设为 null": "Standard flow (flow) and inlet velocity (inletVelocityMs) cannot both be specified; omit flow or set it to null in velocity mode",
    "流量控制模式 (flow) 与给定入口速度 (inletVelocityMs) 不得同时强制指定；若需定速请将 inletControlMode 设为 'velocity' 且不提供 flow": "Flow-control mode cannot specify inletVelocityMs; set inletControlMode='velocity' without flow for velocity control",
    "流量控制模式 (flow) 必须提供 0.1–100 SLM 的标准流量": "Flow-control mode (flow) requires a standard flow rate in 0.1–100 SLM",
    "速度控制模式 (velocity) 必须提供 (0, 50] m/s 范围内的入口速度 inletVelocityMs": "Velocity-control mode (velocity) requires inletVelocityMs in (0, 50] m/s",
    "速度控制模式 (velocity) 仅支持 Python FVM 求解器": "Velocity-control mode (velocity) is only supported by the Python FVM solver",
    "速度控制模式 (velocity) 仅支持双向耦合模式 (coupled)": "Velocity-control mode (velocity) only supports two-way coupled mode (coupled)",
    "速度控制模式 (velocity) 暂不支持工艺时间表 (schedule)，多段工艺请使用流量控制模式": "Velocity-control mode (velocity) does not support multi-stage schedules; use flow-control mode",
    "自适应组分收敛仅支持 Python FVM 求解器": "Adaptive species convergence is only supported by the Python FVM solver",
    "自适应组分收敛暂不支持自定义 Cantera 机理，请使用固定迭代模式": "Adaptive species convergence does not yet support custom Cantera YAML mechanisms; use fixed iteration mode",
    "固定迭代模式不支持自定义欠松弛系数，请切换到自适应组分收敛模式": "Fixed iteration mode does not support custom under-relaxation; switch to adaptive species convergence mode",
    "织构或双位点模型仅支持 Python FVM 双向耦合": "Texture or two-site models are only supported in Python FVM two-way coupled mode",
    "氢气双位点模型仅支持内置甲烷机理，不能叠加原织构模型": "Hydrogen two-site saturation only supports the built-in methane mechanism and cannot be combined with legacy texture coupling",
    "M3 微结构模型仅支持 Python FVM 双向耦合求解器": "M3 microstructure models only support the Python FVM two-way coupled solver",
    "M7 双尺度微结构模型 (m7-dual-scale-tow) 仅支持 Python FVM 双向耦合求解器": "M7 dual-scale tow microstructure model (m7-dual-scale-tow) only supports the Python FVM two-way coupled solver",
    "M8 碳布层合板裂纹微结构模型 (m8-laminate-crack) 仅支持 Python FVM 双向耦合求解器": "M8 carbon-cloth laminate crack microstructure model (m8-laminate-crack) only supports the Python FVM two-way coupled solver",
    "M3 动力学模型仅支持 Python FVM 双向耦合内置甲烷机理": "M3 kinetics models only support the built-in methane mechanism in Python FVM two-way coupled mode",
    "M3 动力学模型不能与传统氢气双位点/局部饱和模型同时启用": "M3 kinetics models cannot be combined with legacy hydrogen two-site or local saturation models",
    "M6 高温炭黑动力学模型 (m6-high-t-soot) 仅支持 Python FVM 双向耦合内置甲烷机理": "M6 high-temperature soot kinetics model (m6-high-t-soot) only supports the built-in methane mechanism in Python FVM two-way coupled mode",
    "M6 高温炭黑动力学模型不能与传统氢气双位点/局部饱和模型同时启用": "M6 high-temperature soot kinetics model cannot be combined with legacy hydrogen two-site or local saturation models",
    "M6 高温/低压甲烷动力学模型 (m6-high-t-soot) 不能与传统氢气双位点/局部饱和模型同时启用": "M6 high-temperature/low-pressure methane kinetics model (m6-high-t-soot) cannot be combined with legacy hydrogen two-site or local saturation models",
    "M7 高温多环芳烃炭黑动力学模型 (m7-high-t-pah-soot) 仅支持 Python FVM 双向耦合内置甲烷机理": "M7 high-temperature heavy-PAH soot kinetics model (m7-high-t-pah-soot) only supports the built-in methane mechanism in Python FVM two-way coupled mode",
    "M7 高温多环芳烃炭黑动力学模型不能与传统氢气双位点/局部饱和模型同时启用": "M7 high-temperature heavy-PAH soot kinetics model cannot be combined with legacy hydrogen two-site or local saturation models",
    "M6 丙烷动力学模型 (m6-propane-pathway) 仅支持 Python FVM 双向耦合内置丙烷机理": "M6 propane kinetics model (m6-propane-pathway) only supports the built-in propane mechanism in Python FVM two-way coupled mode",
    "M6 丙烷动力学模型不能与传统氢气双位点/局部饱和模型同时启用": "M6 propane kinetics model cannot be combined with legacy hydrogen two-site or local saturation models",
    "M8 丙烷重芳烃烟炱动力学模型 (m8-propane-pah) 仅支持 Python FVM 双向耦合内置丙烷机理": "M8 propane heavy-PAH soot kinetics model (m8-propane-pah) only supports the built-in propane mechanism in Python FVM two-way coupled mode",
    "M8 丙烷重芳烃烟炱动力学模型不能与传统氢气双位点/局部饱和模型同时启用": "M8 propane heavy-PAH soot kinetics model cannot be combined with legacy hydrogen two-site or local saturation models",
    "M9 甲烷双层多环芳烃与 CRECK 表面动力学模型 (m9-methane-creck-pah) 仅支持 Python FVM 双向耦合内置甲烷机理": "M9 methane 2-tier PAH & CRECK surface kinetics model (m9-methane-creck-pah) only supports the built-in methane mechanism in Python FVM two-way coupled mode",
    "M9 甲烷双层多环芳烃与 CRECK 表面动力学模型不能与传统氢气双位点/局部饱和模型同时启用": "M9 methane 2-tier PAH & CRECK surface kinetics model cannot be combined with legacy hydrogen two-site or local saturation models",
    "M9 丙烷双层多环芳烃烟炱动力学模型 (m9-propane-2tier-pah) 仅支持 Python FVM 双向耦合内置丙烷机理": "M9 propane 2-tier PAH soot kinetics model (m9-propane-2tier-pah) only supports the built-in propane mechanism in Python FVM two-way coupled mode",
    "M9 丙烷双层多环芳烃烟炱动力学模型不能与传统氢气双位点/局部饱和模型同时启用": "M9 propane 2-tier PAH soot kinetics model cannot be combined with legacy hydrogen two-site or local saturation models",
    "高温石墨壁面反应模式 (graphite-wall) 仅支持 Python FVM 双向耦合内置甲烷或丙烷机理": "Hot graphite wall reaction mode (graphite-wall) only supports built-in methane or propane mechanisms in Python FVM two-way coupled mode",
    "M10 热浮力对流模式 (buoyancyMode) 仅支持 Python FVM 双向耦合求解器": "M10 thermal buoyancy convection mode (buoyancyMode) only supports the Python FVM two-way coupled solver",
    "M10 轴向壁温分布与进气预热模式仅支持 Python FVM 双向耦合求解器": "M10 axial wall temperature profile and inlet gas preheat only support the Python FVM two-way coupled solver",
    "预热斜坡模式 (preheat-ramp) 要求 0 < inletPreheatLengthMm <= 0.8 × 炉膛高度": "Preheat-ramp mode (preheat-ramp) requires 0 < inletPreheatLengthMm <= 0.8 * furnace height",
    "梯形壁温模式 (trapezoid) 要求预热段与冷却段至少一项大于 0 且之和不超过 0.9 × 炉膛高度": "Trapezoid wall profile mode (trapezoid) requires at least one of inletPreheatLengthMm or outletCooldownLengthMm > 0 and their sum <= 0.9 * furnace height",
    "查表壁温模式 (tabulated) 至少需要 2 组 [y_mm, T_C] 测温点": "Tabulated wall profile mode (tabulated) requires at least 2 [y_mm, T_C] measurement points",
    "查表壁温模式 (tabulated) 每个测温点必须包含 [y_mm, T_C] 两个数值": "Tabulated wall profile mode (tabulated) requires each point to contain 2 numeric values [y_mm, T_C]",
    "查表壁温模式 (tabulated) 测温点必须为有限数值": "Tabulated wall profile mode (tabulated) points must contain finite numeric values",
    "查表壁温模式 (tabulated) 高度坐标 y_mm 必须在 [0, 炉膛高度] 范围内": "Tabulated wall profile mode (tabulated) height coordinate y_mm must lie within [0, furnace height]",
    "查表壁温模式 (tabulated) 温度 T_C 必须在 [20, 1450] °C 范围内": "Tabulated wall profile mode (tabulated) temperature T_C must lie within [20, 1450] °C",
    "查表壁温模式 (tabulated) 高度坐标 y_mm 必须严格递增": "Tabulated wall profile mode (tabulated) height coordinates y_mm must be strictly increasing",
    "M10 闭孔后外表面结壳模型 (external-crust) 仅支持 Python FVM 双向耦合内置甲烷或丙烷机理": "M10 post-closure external overcoat crust model (external-crust) only supports built-in methane or propane mechanisms in Python FVM two-way coupled mode",
    "炉温超过 1300 °C 仅支持 M6 高温炭黑动力学模型 (m6-high-t-soot)，当前模型须满足 800–1300 °C": "Temperatures above 1300 °C require the M6 high-temperature soot kinetics model (m6-high-t-soot); the selected model is limited to 800–1300 °C",
    "低于 1.0 kPa 的超低压工况仅支持 M6 高温炭黑动力学模型 (m6-high-t-soot)，当前模型须满足 1.0–100 kPa": "Ultra-low pressures below 1.0 kPa require the M6 high-temperature soot kinetics model (m6-high-t-soot); the selected model is limited to 1.0–100 kPa",
    "工艺时间表温度超过 1300 °C 仅支持 M6 高温炭黑动力学模型 (m6-high-t-soot)，当前模型须满足 800–1300 °C": "Process schedule temperatures above 1300 °C require the M6 high-temperature soot kinetics model (m6-high-t-soot); the selected model is limited to 800–1300 °C",
    "工艺时间表压力低于 1.0 kPa 仅支持 M6 高温炭黑动力学模型 (m6-high-t-soot)，当前模型须满足 1.0–100 kPa": "Process schedule pressures below 1.0 kPa require the M6 high-temperature soot kinetics model (m6-high-t-soot); the selected model is limited to 1.0–100 kPa",
    "炉温超过 1300 °C 仅支持 M6/M7 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot)，当前模型须满足 800–1300 °C": "Temperatures above 1300 °C require an M6/M7 high-temperature soot kinetics model (m6-high-t-soot or m7-high-t-pah-soot); the selected model is limited to 800–1300 °C",
    "低于 1.0 kPa 的超低压工况仅支持 M6/M7 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot)，当前模型须满足 1.0–100 kPa": "Ultra-low pressures below 1.0 kPa require an M6/M7 high-temperature soot kinetics model (m6-high-t-soot or m7-high-t-pah-soot); the selected model is limited to 1.0–100 kPa",
    "工艺时间表温度超过 1300 °C 仅支持 M6/M7 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot)，当前模型须满足 800–1300 °C": "Process schedule temperatures above 1300 °C require an M6/M7 high-temperature soot kinetics model (m6-high-t-soot or m7-high-t-pah-soot); the selected model is limited to 800–1300 °C",
    "工艺时间表压力低于 1.0 kPa 仅支持 M6/M7 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot)，当前模型须满足 1.0–100 kPa": "Process schedule pressures below 1.0 kPa require an M6/M7 high-temperature soot kinetics model (m6-high-t-soot or m7-high-t-pah-soot); the selected model is limited to 1.0–100 kPa",
    "炉温超过 1300 °C 仅支持 M6/M7/M8 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah)，当前模型须满足 800–1300 °C": "Temperatures above 1300 °C require an M6/M7/M8 high-temperature soot kinetics model (m6-high-t-soot, m7-high-t-pah-soot, or m8-propane-pah); the selected model is limited to 800–1300 °C",
    "低于 1.0 kPa 的超低压工况仅支持 M6/M7/M8 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah)，当前模型须满足 1.0–100 kPa": "Ultra-low pressures below 1.0 kPa require an M6/M7/M8 high-temperature soot kinetics model (m6-high-t-soot, m7-high-t-pah-soot, or m8-propane-pah); the selected model is limited to 1.0–100 kPa",
    "工艺时间表温度超过 1300 °C 仅支持 M6/M7/M8 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah)，当前模型须满足 800–1300 °C": "Process schedule temperatures above 1300 °C require an M6/M7/M8 high-temperature soot kinetics model (m6-high-t-soot, m7-high-t-pah-soot, or m8-propane-pah); the selected model is limited to 800–1300 °C",
    "工艺时间表压力低于 1.0 kPa 仅支持 M6/M7/M8 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah)，当前模型须满足 1.0–100 kPa": "Process schedule pressures below 1.0 kPa require an M6/M7/M8 high-temperature soot kinetics model (m6-high-t-soot, m7-high-t-pah-soot, or m8-propane-pah); the selected model is limited to 1.0–100 kPa",
    "炉温超过 1300 °C 仅支持 M6/M7/M8/M9 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah / m9-methane-creck-pah / m9-propane-2tier-pah)，当前模型须满足 800–1300 °C": "Temperatures above 1300 °C require an M6/M7/M8/M9 high-temperature soot kinetics model (m6-high-t-soot, m7-high-t-pah-soot, m8-propane-pah, m9-methane-creck-pah, or m9-propane-2tier-pah); the selected model is limited to 800–1300 °C",
    "低于 1.0 kPa 的超低压工况仅支持 M6/M7/M8/M9 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah / m9-methane-creck-pah / m9-propane-2tier-pah)，当前模型须满足 1.0–100 kPa": "Ultra-low pressures below 1.0 kPa require an M6/M7/M8/M9 high-temperature soot kinetics model (m6-high-t-soot, m7-high-t-pah-soot, m8-propane-pah, m9-methane-creck-pah, or m9-propane-2tier-pah); the selected model is limited to 1.0–100 kPa",
    "工艺时间表温度超过 1300 °C 仅支持 M6/M7/M8/M9 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah / m9-methane-creck-pah / m9-propane-2tier-pah)，当前模型须满足 800–1300 °C": "Process schedule temperatures above 1300 °C require an M6/M7/M8/M9 high-temperature soot kinetics model (m6-high-t-soot, m7-high-t-pah-soot, m8-propane-pah, m9-methane-creck-pah, or m9-propane-2tier-pah); the selected model is limited to 800–1300 °C",
    "工艺时间表压力低于 1.0 kPa 仅支持 M6/M7/M8/M9 高温炭黑动力学模型 (m6-high-t-soot / m7-high-t-pah-soot / m8-propane-pah / m9-methane-creck-pah / m9-propane-2tier-pah)，当前模型须满足 1.0–100 kPa": "Process schedule pressures below 1.0 kPa require an M6/M7/M8/M9 high-temperature soot kinetics model (m6-high-t-soot, m7-high-t-pah-soot, m8-propane-pah, m9-methane-creck-pah, or m9-propane-2tier-pah); the selected model is limited to 1.0–100 kPa",
    "CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m6-propane-pathway)": "CVI-7/1 literature benchmarks cover methane cases only and do not support the propane kinetics model (m6-propane-pathway)",
    "CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m8-propane-pah)": "CVI-7/1 literature benchmarks cover methane cases only and do not support the propane kinetics model (m8-propane-pah)",
    "CVI-7/1 文献基准仅包含甲烷工况，不支持丙烷动力学模型 (m9-propane-2tier-pah)": "CVI-7/1 literature benchmarks cover methane cases only and do not support the propane kinetics model (m9-propane-2tier-pah)",
    "M4 热边界模式 (danckwerts-pid) 仅支持 Python FVM 双向耦合求解器": "M4 thermal boundary mode (danckwerts-pid) only supports the Python FVM two-way coupled solver",
    "M4 子步守恒模式仅支持 Python FVM 双向耦合求解器": "M4 substep conservation mode only supports the Python FVM two-way coupled solver",
    "M4 织构-密度耦合模型 (zhang2002-h2-ch4) 仅支持 Python FVM 双向耦合甲烷机理且需同时启用 textureDensityCoupling": "M4 texture-density model (zhang2002-h2-ch4) requires Python FVM two-way coupled methane mode with textureDensityCoupling enabled",
    "M4 化学摩尔膨胀 / Stefan 流仅支持 Python FVM 双向耦合内置机理（暂不支持自定义 Cantera 机理）": "M4 chemical molar expansion / Stefan flow only supports built-in mechanisms in Python FVM two-way coupled mode (custom Cantera YAML unsupported)",
    "双孔径扩散仅支持 Python FVM 双向耦合": "Bimodal pore diffusion only supports Python FVM two-way coupled mode",
    "测点名称须唯一": "Sensor labels must be unique",
    "导入气相机理需要甲烷或丙烷进料": "Custom gas-phase mechanism requires methane or propane precursor feed",
    "两尺度求解适用于恒定工况下的平板单层或堆叠装填": "Two-scale solver applies to steady single or stacked slab layouts only",
    "面对面辐射需要自动或三维求解": "Surface-to-surface radiation requires auto or 3D solver mode",
    "多温区温度须提供下/中/上 3 个 800–1300 °C 的数值": "Multi-zone temperatures must provide 3 values (bottom/middle/top) in 800–1300 °C",
    "多温区温度须提供下/中/上 3 个 800–1450 °C 的数值": "Multi-zone temperatures must provide 3 values (bottom/middle/top) in 800–1450 °C",
    "STL 装填需要使用自动或三维求解": "Imported STL preform geometry requires auto or 3D solver mode",
    "翻转和表层去积碳只能在已有沉积段之后执行": "Flipping and surface de-crusting can only be scheduled after an initial deposition stage",
    "工艺时间表总时长不得超过 500 h": "Total process schedule duration cannot exceed 500 h",
    "初始密度相对纤维骨架密度过高，初始孔隙率必须至少保留 8%": "Initial density is too close to fiber skeletal density; initial porosity must be at least 8%",
    "初始密度超过 0.60 g/cm³ 仅支持 M8 预碳化碳布层合板裂纹模型 (m8-laminate-crack)，当前模型须满足 0.10–0.60 g/cm³": "Initial density above 0.60 g/cm³ requires the M8 pre-carbonized cloth laminate crack model (m8-laminate-crack); the selected model is limited to 0.10–0.60 g/cm³",
    "装填高度超出炉膛有效区域，请减少层数、厚度或层间距": "Loading height exceeds the active furnace chamber; reduce layer count, thickness, or gap",
    "偏心进出气口不能用轴对称求解表示，请使用自动或全三维求解": "Off-axis inlet/outlet ports cannot be modeled in axisymmetric mode; use auto or full 3D mode",
    "竖直圆筒壁厚过大，内径必须至少保留 20 mm": "Vertical tube wall thickness is too large; inner diameter must remain at least 20 mm",
    "速度控制模式 (velocity) 下不能扫描标准流量 (flow)，请切换到 flow 模式或选择其他扫描参数": "Cannot sweep standard flow (flow) in velocity-control mode; switch to flow mode or select another parameter",
    "该参数由工艺时间表控制，请调整工艺段或选择其他扫描参数": "This parameter is controlled by the process schedule; adjust segments or choose another sweep parameter",
    "扫描区间端点必须为有限数值": "Sweep range endpoints must be finite numbers",
    "扫描最小值必须严格小于最大值": "Sweep minimum must be strictly less than maximum",
    # boundary_audit.py & solver_flow.py & solver_coupled.py
    "进气口完全无可通流网格单元，无法按给定入口速度换算流量": "Inlet port has no open flow grid cells; cannot convert inlet velocity to flow rate",
    "给定入口速度换算得到的等效标准流量无效": "Equivalent standard flow rate converted from inlet velocity is invalid",
    "进气口完全无可通流网格单元，请增大开口、加密网格或移动遮挡构件": "Inlet port has no open flow cells; enlarge port opening, refine mesh, or move obstructing parts",
    "出气口没有可通流网格单元，请增大开口、加密网格或移动遮挡构件": "Outlet port has no open flow cells; enlarge port opening, refine mesh, or move obstructing parts",
    "仿真任务已中止": "Simulation cancelled",
    "独立盲测验证已中止": "Independent blind validation cancelled",
    "两尺度求解每个层位需要一块与工艺厚度一致的平板预制体": "Two-scale solver requires one slab preform per layer matching the configured thickness",
    "不能同时指定 isothermal_grid 与 custom_grid": "Cannot specify both isothermal_grid and custom_grid",
    "等温对照需要尺寸匹配的轴对称网格及恒定电阻炉工况": "Isothermal control requires a dimension-matched axisymmetric grid and steady resistance-heating conditions",
    "自定义轴对称网格需要尺寸匹配的恒定电阻炉工况": "Custom axisymmetric grid requires dimension-matched steady resistance-heating conditions",
    "轴对称求解只适用于居中圆柱/环形碳毡；分块料架或偏心碳毡请使用三维求解": "Axisymmetric solver applies only to centered cylindrical/annular preforms; use 3D mode for racks or off-axis parts",
    "当前碳毡装填在翻转前后的网格体积分布不同，请使用对称装填": "Preform loading grid volume is not symmetric under flipping; use a symmetric loading",
    "去积碳深度小于当前网格能分辨的范围，请细化网格或增大深度": "De-crusting depth is smaller than grid resolution; refine the mesh or increase strip depth",
    "反应器网格未分辨所有预制体，请细化网格或提高层间距": "Reactor grid did not resolve all preforms; refine the mesh or increase inter-layer gap",
    "数值求解出现非有限值，请检查边界与网格设置": "Non-finite values encountered during numerical solve; check boundary and mesh settings",
    # benchmarks.py & li2008.py
    "启用 M4 织构-密度耦合模型 (zhang2002-h2-ch4) 必须同时启用 textureDensityCoupling": "Enabling M4 texture-density model (zhang2002-h2-ch4) requires textureDensityCoupling=true",
    "启用 M4 织构-密度耦合模型 (zhang2002-h2-ch4) 必须同时启用 texture_density_coupling": "Enabling M4 texture-density model (zhang2002-h2-ch4) requires texture_density_coupling=True",
    "氢气双位点模型不能与织构-密度耦合同时启用": "Hydrogen two-site model cannot be combined with texture-density coupling",
    "未知 Li 2008 边界对照": "Unknown Li 2008 boundary configuration",
    "Li 2008 需要在 30 和 90 h 精确保存截面": "Li 2008 requires exact slice output at 30 h and 90 h (macroSteps in 4, 8, or 16)",
    "Li 2008 组分迭代下限仅支持 3、8 或 16": "Li 2008 minimum species iterations must be 3, 8, or 16",
    "Li 2008 跨工况复核需关闭拟合并保持名义倍率": "Li 2008 transfer check requires fitSharedScale=false and nominal scaling factors (1.0)",
    "共享跨工况拟合必须至少同时包含三个独立文献工况；单端点请关闭 fitSharedScale": "Shared cross-case fitting requires at least 3 literature cases; disable fitSharedScale for single cases",
    "Li 2008 M3 消融需要 macro_steps 为 4、8 或 16 以在 30 h 与 90 h 精确保存截面": "Li 2008 M3 ablation requires macro_steps in 4, 8, or 16 for exact 30 h and 90 h slices",
    "Li 2008 密度采样无效": "Invalid Li 2008 density sample",
    "Li 2008 切片超出计算域": "Li 2008 slice band lies outside the computational domain",
    "Li 2008 取样需要轴对称原生截面": "Li 2008 sampling requires an axisymmetric native slice",
    # calibration.py & intake_audit.py
    "每个标定点必须且只能提供 massGainG、relativeMassGainPct 或 meanDensity 之一": "Each calibration point must specify exactly one of massGainG, relativeMassGainPct, or meanDensity",
    "标定点时间不能重复": "Calibration point times must be unique",
    "至少需要一个 timeHours > 0 的标定点": "At least one calibration point with timeHours > 0 is required",
    "meanDensity 标定点低于初始密度，物理上不可用于增密标定": "meanDensity calibration point is below initialDensity and physically invalid for densification",
    "meanDensity 标定点超过求解器在 6% 闭口残余孔隙率下可达到的致密化上限": "meanDensity calibration point exceeds the solver densification ceiling at 6% closed residual porosity",
    "minScale 必须小于 maxScale": "minScale must be less than maxScale",
    "仿真结果缺少时间序列，无法标定": "Simulation result is missing time-series frames required for calibration",
    "标定网格未解析到有效碳毡体积；请改用 standard/fine 网格或检查装填几何": "Calibration mesh resolved zero porous felt volume; use standard/fine grid or check loading geometry",
    "即使 fine 网格也无法解析有效碳毡体积，请检查装填几何或样品尺寸": "Zero porous felt volume resolved even on the fine grid; check loading geometry or specimen dimensions",
    "标定任务已中止": "Calibration cancelled",
    "观测时间不能超过炉次时长": "Observation time cannot exceed total furnace duration",
    "标定需要确定的炉次时长，不能启用目标密度提前停机": "Calibration requires a fixed furnace duration; targetMeanDensity early stop cannot be enabled",
    "分层密度应在 (0, 3] g/cm³ 内": "Layer densities must lie within (0, 3] g/cm³",
    "分层密度低于初始密度，物理上不可用于增密标定": "Layer density is below initialDensity and physically invalid for densification",
    "分层密度超过求解器在 6% 闭口残余孔隙率下可达到的致密化上限": "Layer density exceeds the solver densification ceiling at 6% closed residual porosity",
    "训练与盲测炉次编号不能重复": "Training and holdout runIds must be unique",
    "训练与盲测炉次编号不能重复（忽略大小写与空白）": "Training and holdout runIds must be unique (case- and whitespace-insensitive)",
    "多炉次标定的训练与盲测炉次必须使用一致的气源、微结构模型与动力学模型": "All training and holdout runs must share the same gas, microstructureModel, and kineticsModel",
    "多参数标定已中止": "Multi-parameter calibration cancelled",
    "该炉次包标记为 isSynthetic=true（合成示例数据，非真实工业炉实测数据）": "Campaign is marked isSynthetic=true (demo/template data, not real industrial furnace measurements)",
    "未提供任何盲测留出炉次 (holdoutRuns)，无法独立评估跨炉次泛化误差": "No blind holdoutRuns provided; multi-run generalization cannot be independently verified",
    # digital_twin.py
    "PLC 日志缺少表头行": "PLC CSV log is missing a header row",
    "PLC 日志缺少温度列 (temp_C 或 temp_zone1_C..3)": "PLC CSV log is missing temperature column (temp_C or temp_zone1_C..3)",
    "PLC 日志至少需要 2 行有效时间点数据": "PLC CSV log requires at least 2 valid time-series rows",
    # field_store.py & geometry.py & mesh_import.py
    "没有可保存的三维场数据": "No 3D field data available to save",
    "场数据编号无效": "Invalid field artifact ID",
    "场数据已过期或不存在": "Field artifact has expired or does not exist",
    "切片轴须为 xy、zy 或 xz": "Slice axis must be one of xy, zy, or xz",
    "当前网格无法分辨 STL 装填，请使用更细的网格": "Current mesh cannot resolve the imported STL geometry; use a finer grid",
    "炉膛与装填之间的环隙过小，无法布置三维感应石墨受感体": "Annular gap between furnace wall and loading is too small for the 3D induction graphite susceptor",
    "STL 表面须由闭合三角面组成": "STL surface must consist of closed triangular facets",
    "STL 坐标须为有限数值": "STL coordinates must be finite numbers",
    "STL 装填超出炉膛范围，请检查单位及零件尺寸": "Imported STL loading exceeds the furnace chamber; check units and part dimensions",
    "STL 含有退化三角面": "STL geometry contains degenerate triangles",
    "STL 表面未封闭或包含非流形边": "STL surface is not watertight or contains non-manifold edges",
    "STL 纵向交点无法配对，请修复自相交的表面": "STL vertical ray intersections failed parity pairing; repair self-intersecting surface",
    # jobs.py & persistence.py
    "作业已取消": "Job cancelled",
    "启动求解": "Starting solver",
    "后台作业求解失败": "Background job solve failed",
    "后台求解超时或计算实例意外中断，请降低网格分辨率或缩短时间步后重试": "Background solve timed out or the worker instance terminated unexpectedly; reduce grid resolution or time steps and retry",
    "后台任务排队超时，队列消费者未能接单，请重新提交": "Background job timed out in queue before a worker claimed it; please resubmit",
    "psycopg 未安装，无法连接 Neon Postgres": "psycopg is not installed; cannot connect to Neon Postgres",
    "未配置 BLOB_READ_WRITE_TOKEN，无法上传至 Vercel Blob": "BLOB_READ_WRITE_TOKEN is not configured; cannot upload to Vercel Blob",
    "未配置 BLOB_READ_WRITE_TOKEN，无法读取 Vercel Blob": "BLOB_READ_WRITE_TOKEN is not configured; cannot read from Vercel Blob",
    # mechanism.py
    "Cantera YAML 需要内联定义，且不能使用 YAML 锚点、别名及标签": "Cantera YAML must be defined inline without YAML anchors, aliases, or custom tags",
    "Cantera YAML 的嵌套层数过多": "Cantera YAML exceeds maximum nesting depth",
    "Cantera YAML 格式无效": "Invalid Cantera YAML syntax",
    "Cantera YAML 顶层需要定义 phases、species 和 reactions": "Cantera YAML top level must define phases, species, and reactions",
    "Cantera YAML 需要单个内联气相": "Cantera YAML must define a single inline gas phase",
    "气相必须使用 ideal-gas、gas kinetics 和内联 reactions": "Gas phase must use ideal-gas thermo, gas kinetics, and inline reactions",
    "机理只能使用当前 FVM 支持的组分，且必须逐一列出": "Mechanism may only use FVM-supported species, each explicitly listed",
    "机理组分名称重复": "Duplicate species names in mechanism",
    "机理组分须包含完整的内联定义": "Mechanism species must include complete inline definitions",
    "无效的机理组分定义": "Invalid mechanism species definition",
    "机理组分的元素式或热力学模型不受支持": "Unsupported elemental composition or thermodynamic model in mechanism species",
    "机理组分定义缺失或重复": "Missing or duplicate mechanism species definitions",
    "需要 1–96 个受支持的质量作用气相反应": "Mechanism requires 1–96 supported mass-action gas-phase reactions",
    "Cantera YAML 包含无效数值或类型": "Cantera YAML contains invalid values or types",
    "当前服务端未安装 Cantera，无法加载自定义气相 YAML 机理；内置机理可正常运行": "Cantera is not installed on the server; custom YAML gas mechanisms are unavailable while built-in mechanisms run normally",
    "Cantera 无法加载机理，请检查反应式、物质守恒、热力学数据和单位": "Cantera failed to load mechanism; check equations, element balance, thermo data, and units",
    "机理须包含当前前驱体、C₂H₄、C₂H₂、C₆H₆、H₂ 和当前载气": "Mechanism must include the active precursor, C₂H₄, C₂H₂, C₆H₆, H₂, and the active carrier gas",
    "自定义气相机理在当前温压条件生成了非有限速率": "Custom gas mechanism produced non-finite reaction rates at the current temperature and pressure",
    # openfoam_engine.py
    "OpenFOAM 算例导出与求解暂不支持 M3/M4 候选微结构、动力学、热边界、子步守恒、织构密度或摩尔膨胀流模型，请先切回 legacy 默认模型": "OpenFOAM case export and solve do not yet support M3/M4 microstructure, kinetics, thermal boundary, substep conservation, texture-density, or molar-expansion models; switch back to legacy defaults first",
    "OpenFOAM 算例导出与求解暂不支持 M3/M4/M6/M7 候选微结构、动力学、壁面反应、热边界、子步守恒、织构密度或摩尔膨胀流模型，请先切回 legacy 默认模型": "OpenFOAM case export and solve do not yet support M3/M4/M6/M7 microstructure, kinetics, wall reaction, thermal boundary, substep conservation, texture-density, or molar-expansion models; switch back to legacy defaults first",
    "OpenFOAM 算例导出与求解暂不支持 M3/M4/M6/M7/M8 候选微结构、动力学、壁面反应、热边界、子步守恒、织构密度或摩尔膨胀流模型，请先切回 legacy 默认模型": "OpenFOAM case export and solve do not yet support M3/M4/M6/M7/M8 microstructure, kinetics, wall reaction, thermal boundary, substep conservation, texture-density, or molar-expansion models; switch back to legacy defaults first",
    "OpenFOAM 算例导出与求解暂不支持 M3/M4/M6/M7/M8/M9 候选微结构、动力学、壁面反应、热边界、子步守恒、织构密度或摩尔膨胀流模型，请先切回 legacy 默认模型": "OpenFOAM case export and solve do not yet support M3/M4/M6/M7/M8/M9 microstructure, kinetics, wall reaction, thermal boundary, substep conservation, texture-density, or molar-expansion models; switch back to legacy defaults first",
    "OpenFOAM 算例导出与求解暂不支持 M3/M4/M6/M7/M8/M9/M10 候选微结构、动力学、壁面反应、热边界、子步守恒、织构密度、摩尔膨胀流、热浮力、轴向壁温或外表面结壳模型，请先切回 legacy 默认模型": "OpenFOAM case export and solve do not yet support M3/M4/M6/M7/M8/M9/M10 microstructure, kinetics, wall reaction, thermal boundary, substep conservation, texture-density, molar-expansion, thermal buoyancy, axial wall profile, or external overcoat models; switch back to legacy defaults first",
    "OpenFOAM 引擎仅支持流量控制模式 (flow)": "OpenFOAM engine only supports flow-control mode (flow)",
    "OpenFOAM 仿真已取消": "OpenFOAM simulation cancelled",
    "OpenFOAM + Cantera 耦合求解": "OpenFOAM + Cantera coupled solve",
    # optimizer.py & studies.py & sweep.py
    "速度控制模式 (velocity) 下不能将标准流量 (flow) 设为优化变量，请切换到 flow 模式或移除 flow 变量": "Cannot optimize standard flow (flow) in velocity-control mode; switch to flow mode or remove flow",
    "多目标工艺优化已中止": "Multi-objective optimization cancelled",
    "网格研究已中止": "Mesh sensitivity study cancelled",
    "时间步研究仅支持 Python FVM": "Time-step study only supports the Python FVM solver",
    "时间步研究要求正时长、恒定工况和固定步长": "Time-step study requires positive duration, steady operating conditions, and fixed macro steps",
    "时间步研究已中止": "Time-step study cancelled",
    "速度控制模式 (velocity) 下不能对标准流量 (flow) 进行不确定度采样": "Cannot sample standard flow (flow) for uncertainty quantification in velocity-control mode",
    "请提供至少一个受支持的采样参数": "Please provide at least one supported uncertain parameter",
    "不确定度分析仅支持 Python FVM": "Uncertainty quantification only supports the Python FVM solver",
    "分段或分区控温时不能采样全局炉温": "Cannot sample global temperature when multi-stage schedule or zoneTemperatures is active",
    "两尺度求解不支持双孔径采样": "Two-scale solver does not support bimodal pore-size sampling",
    "不确定度分析已中止": "Uncertainty analysis cancelled",
    "参数扫描已中止": "Parameter sweep cancelled",
}

_REGEX_ERRORS_EN: tuple[tuple[re.Pattern[str], Any], ...] = (
    (re.compile(r"^测点「(.+?)」超出炉膛$"), lambda m: f'Sensor "{m.group(1)}" lies outside the furnace chamber'),
    (re.compile(r"^端口开口尺寸不能超过 (.+?) mm$"), lambda m: f"Port opening size cannot exceed {m.group(1)} mm"),
    (re.compile(r"^装配对象字段 (.+?) 必须为有限数值$"), lambda m: f"Arrangement object field '{m.group(1)}' must be a finite number"),
    (re.compile(r"^参数 (.+?) 扫描范围必须在 \[(.+?), (.+?)\] 内$"), lambda m: f"Sweep range for '{m.group(1)}' must lie within [{m.group(2)}, {m.group(3)}]"),
    (re.compile(r"^优化变量 (.+?) 范围须在 (.+?)–(.+?) 之间且下限小于上限$"), lambda m: f"Optimization variable '{m.group(1)}' bounds must lie within {m.group(2)}–{m.group(3)} with min < max"),
    (re.compile(r"^(.+?) 的采样范围须位于 (.+?)–(.+?) 内，且下限小于上限$"), lambda m: f"Uncertainty range for '{m.group(1)}' must lie within {m.group(2)}–{m.group(3)} with min < max"),
    (re.compile(r"^Google 授权码交换失败 \(HTTP (\d+)\)$"), lambda m: f"Google authorization code exchange failed (HTTP {m.group(1)})"),
    (re.compile(r"^您当前已有 (\d+) 个运行/排队中的后台任务（上限 (\d+) 个），请等待完成或中止后再提交$"), lambda m: f"You already have {m.group(1)} active/queued background job(s) (limit {m.group(2)}); wait for completion or cancel one before submitting"),
    (re.compile(r"^权限不足：需要 (.+?) 及以上角色$"), lambda m: f"Insufficient permissions: requires role '{m.group(1)}' or higher"),
    (re.compile(r"^三维电势求解未收敛 \(cg info=(.+?)\)，不能继续计算 E-CVI 焦耳热$"), lambda m: f"3D electric potential solve did not converge (cg info={m.group(1)}); cannot compute E-CVI Joule heating"),
    (re.compile(r"^OpenFOAM 求解失败，退出码 (.+)$"), lambda m: f"OpenFOAM solve failed with exit code {m.group(1)}"),
    (re.compile(r"^(.+?) 观测时间超出仿真范围$"), lambda m: f"Run '{m.group(1)}' observation time exceeds simulated duration"),
    (re.compile(r"^(.+?) 训练炉次流量平衡未达标$"), lambda m: f"Training run '{m.group(1)}' failed flow mass-balance check"),
    (re.compile(r"^(.+?) 分层数据与网格解析的装填层不匹配$"), lambda m: f"Run '{m.group(1)}' layer densities do not match grid-resolved porous layers"),
    (re.compile(r"^(.+?) 即使 fine 网格也无法解析有效碳毡体积，请检查装填几何或样品尺寸$"), lambda m: f"Run '{m.group(1)}' resolved zero porous felt volume even on the fine grid; check loading geometry or specimen dimensions"),
    (re.compile(r"^分层密度数量 \((\d+)\) 与装填配置层数 \((\d+)\) 不匹配$"), lambda m: f"finalLayerDensities count ({m.group(1)}) does not match configured layer count ({m.group(2)})"),
    (re.compile(r"^训练与盲测炉次存在完全相同的工况与观测指纹（数据泄漏：(.+?)）$"), lambda m: f"Identical (config, points, finalLayerDensities) fingerprint found across training and holdout splits ({m.group(1)})"),
    (re.compile(r"^炉次 (.+?) 的分层密度超出物理范围 \[(.+?), (.+?)\] g/cm³$"), lambda m: f"Run {m.group(1)} has finalLayerDensities outside physical range [{m.group(2)}, {m.group(3)}] g/cm³"),
    (re.compile(r"^炉次 (.+?) 提供了 (\d+) 个分层密度，但当前装填配置对应 (\d+) 层$"), lambda m: f"Run {m.group(1)} provides {m.group(2)} finalLayerDensities, expected {m.group(3)} from configured layout/layers"),
    (re.compile(r"^gasFlowBasis「(.+?)」未明确声明标准状态 STP \(273\.15 K / 101\.325 kPa\)，请确认质量流量计换算基准$"), lambda m: f"gasFlowBasis '{m.group(1)}' does not explicitly specify STP (273.15 K / 101.325 kPa); verify MFC unit conversion before ingestion"),
)


def localize_error_message(message: str, locale: Locale) -> str:
    """Translate backend Chinese error details cleanly into English when locale == 'en'."""
    if locale != "en" or not message:
        return message
    text = str(message).strip()
    if text.startswith("Value error, "):
        inner = text[len("Value error, "):]
        return localize_error_message(inner, locale)
    exact = _EXACT_ERRORS_EN.get(text)
    if exact is not None:
        return exact
    for zh_pref, en_pref in _WRAPPER_PREFIX_EN:
        if text.startswith(zh_pref):
            tail = text[len(zh_pref):]
            return en_pref + localize_error_message(tail, locale)
    for pattern, formatter in _REGEX_ERRORS_EN:
        match = pattern.match(text)
        if match:
            return formatter(match)
    return text


# ---------------------------------------------------------------------------
# 2. Structured Warning & Prose Dictionaries (Boundary, Validation, Solver, Soot)
# ---------------------------------------------------------------------------

def _format_boundary_warning_en(code: str, params: Mapping[str, Any], fallback: str = "") -> str:
    if code == "BOUNDARY_INLET_BLOCKED":
        return "Inlet port is completely occluded or has no open flow grid cells"
    if code == "BOUNDARY_INLET_OCCLUDED":
        return (
            f"Inlet port is partially occluded by solids ({float(params.get('occludedPct', 0.0)):.1f}% blocked); "
            f"open flow area is {float(params.get('openAreaMm2', 0.0)):.2f} mm², raising actual inlet velocity accordingly"
        )
    if code == "BOUNDARY_AREA_MISMATCH":
        return (
            f"Discretized open grid area ({float(params.get('openAreaMm2', 0.0)):.2f} mm²) differs from nominal "
            f"aperture area ({float(params.get('nominalAreaMm2', 0.0)):.2f} mm²) by {float(params.get('diffPct', 0.0)):+.1f}%; "
            "refine the mesh or verify port dimensions"
        )
    if code == "BOUNDARY_OUTLET_TANGENTIAL":
        return (
            f"Significant tangential flow enters the outlet boundary ({float(params.get('tangentialPct', 0.0)):.1f}% of net outlet volumetric flux); "
            "default species outlet uses normal-face flux accounting (B5 audit only, default solution unchanged)"
        )
    if code == "BOUNDARY_B6A_VOL_RELAX":
        step_idx = params.get("stepIndex")
        prefix = f"Step {int(step_idx)}: " if step_idx is not None else ""
        return (
            f"{prefix}Flow vs. species inlet volumetric flux differs by {float(params.get('diffPct', 0.0)):+.3f}% "
            "due to thermal relaxation lag (B6a audit)"
        )
    if code == "BOUNDARY_INLET_TEMP_NONUNIFORM":
        return (
            f"Inlet grid temperature is non-uniform ({float(params.get('minK', 0.0)):.1f}–{float(params.get('maxK', 0.0)):.1f} K); "
            "check inlet-region materials and thermal boundary conditions"
        )
    if code == "BOUNDARY_FLOW_MASS_FLUX_ERR":
        return f"Discrete flow inlet mass flux deviates from the analytical SLM reference by {float(params.get('errPct', 0.0)):+.3f}%"
    if code == "BOUNDARY_SPECIES_CARBON_FLUX_ERR":
        return f"Discrete species inlet carbon molar flux deviates from the analytical SLM reference by {float(params.get('errPct', 0.0)):+.3f}%"
    if code == "BOUNDARY_INLET_FALLBACK_RELOCATED":
        return "Inlet grid cell placement fell back to a relocated position"
    return _translate_boundary_warning_regex_en(fallback)


_BOUNDARY_WARN_REGEX_EN: tuple[tuple[re.Pattern[str], Any], ...] = (
    (re.compile(r"^进气口完全被遮挡或无可通流网格单元$"), lambda _: "Inlet port is completely occluded or has no open flow grid cells"),
    (re.compile(r"^进气口存在固体遮挡（遮挡比例 ([0-9.]+)%），有效通流面积 ([0-9.]+) mm²，入口实际速度相应抬升$"),
     lambda m: f"Inlet port is partially occluded by solids ({m.group(1)}% blocked); open flow area is {m.group(2)} mm², raising actual inlet velocity accordingly"),
    (re.compile(r"^离散网格通流面积 \(([0-9.]+) mm²\) 与名义开口面积 \(([0-9.]+) mm²\) 偏差达 ([+\-0-9.]+)%，建议加密网格或核对开口尺寸$"),
     lambda m: f"Discretized open grid area ({m.group(1)} mm²) differs from nominal aperture area ({m.group(2)} mm²) by {m.group(3)}%; refine the mesh or verify port dimensions"),
    (re.compile(r"^出口边界存在显著切向汇流（占净出口体积流量的 ([0-9.]+)%），当前默认组分出口采用法向面通量口径（B5 仅审计不改默认解）$"),
     lambda m: f"Significant tangential flow enters the outlet boundary ({m.group(1)}% of net outlet volumetric flux); default species outlet uses normal-face flux accounting (B5 audit only, default solution unchanged)"),
    (re.compile(r"^(?:第 (\d+) 步)?流动与组分入口体积通量存在 ([+\-0-9.]+)% 温态松弛偏差（B6a 审计）$"),
     lambda m: f"{('Step ' + m.group(1) + ': ') if m.group(1) is not None else ''}Flow vs. species inlet volumetric flux differs by {m.group(2)}% due to thermal relaxation lag (B6a audit)"),
    (re.compile(r"^进气口网格温度不均匀（([0-9.]+)–([0-9.]+) K），请核查入口区域材质与热边界$"),
     lambda m: f"Inlet grid temperature is non-uniform ({m.group(1)}–{m.group(2)} K); check inlet-region materials and thermal boundary conditions"),
    (re.compile(r"^离散流动入口质量通量与解析 SLM 基准偏差 ([+\-0-9.]+)%$"),
     lambda m: f"Discrete flow inlet mass flux deviates from the analytical SLM reference by {m.group(1)}%"),
    (re.compile(r"^离散组分入口碳摩尔通量与解析 SLM 基准偏差 ([+\-0-9.]+)%$"),
     lambda m: f"Discrete species inlet carbon molar flux deviates from the analytical SLM reference by {m.group(1)}%"),
    (re.compile(r"^进气口网格位置发生重定位回退$"), lambda _: "Inlet grid cell placement fell back to a relocated position"),
)


def _translate_boundary_warning_regex_en(msg: str) -> str:
    for pat, fn in _BOUNDARY_WARN_REGEX_EN:
        m = pat.match(msg)
        if m:
            return fn(m)
    return localize_error_message(msg, "en")


_WINDOW_ISSUE_EN: dict[str, str] = {
    "WINDOW_SCHEDULE": "Built-in literature validation assumes steady conditions; multi-stage schedules require independent verification.",
    "WINDOW_IMPORTED_MESH": "Imported geometry requires independent mesh and experimental verification.",
    "WINDOW_SURFACE_RADIATION": "Surface-to-surface radiation assumes transparent gas and isothermal furnace walls; independent thermal verification is required.",
    "WINDOW_TWO_SCALE": "Two-scale solver freezes the reactor gas field; densification feedback and slab through-thickness profiles require verification.",
    "WINDOW_BIMODAL_PORE": "Bimodal pore diffusion requires pore-size distribution measurements and independent densification verification.",
    "WINDOW_SITE_SAT_LOCAL": "Local temperature-hydrogen saturation was developed on Li and Tang data (including reaction-generated H₂); temperature correction varies only within 1343–1398 K and is not independently validated.",
    "WINDOW_SITE_SAT_FEED": "Hydrogen two-site saturation was developed on Li radial data and is not independently validated; site fraction caps above inlet H₂/CH₄ = 0.5.",
    "WINDOW_TEXTURE_LEGACY": "Local pyrocarbon texture-to-density coupling requires independent material measurement.",
    "WINDOW_M3_TS_BOSANQUET": "M3 trial microstructure model (ts-bosanquet) active: Tomadakis–Sotirchos (1993) / Vignoles (2007) Table I split (τ_b, τ_K) Bosanquet diffusion and Tomadakis–Robertson (2005) permeability; excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M3_RIKVOLD_STELL": "Experimental M3/M4 microstructure model (rikvold-stell-ts) active: Rikvold–Stell (1985) / Coindreau–Vignoles (2005) analytical S_v, TS/TR transport, and M4-P2 percolation-consistent smooth closure (band=0.04); pair with substepConservationMode on coarse 4-step runs; excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M3_LH_SATURATED": "M3 trial kinetics model (m3-lh-saturated / F1) active: single-site Langmuir–Hinshelwood H₂ inhibition (K_H2=4.0 m³/mol) with wall-saturated CH₄ activation (S_sat=2.5×10⁴ m⁻¹); excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M3_LH_PATHWAY": "M3 trial kinetics model (m3-lh-pathway / F4) active: competitive single-site LH inhibition (K_H2=3.8, K_HC=2.5 m³/mol), wall-saturated CH₄ activation (S_sat=1.8×10⁴ m⁻¹), and Cantera GRI-3.0 1% C₂H₄ (0.2 s, y_C2H2=1.0) carbon/hydrogen-conserving pathway; excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M6_PROPANE_PATHWAY": "M6 atom-balanced propane kinetics model (m6-propane-pathway) active: CRECK C1–C3 HT homogeneous cracking tables, explicit C₂H₂ aromatization pathway, and competitive single-site LH H₂ inhibition (propane feed only); excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M6_HIGH_T_SOOT": "M6 high-temperature/low-pressure methane & soot kinetics model (m6-high-t-soot) active: isothermal Cantera GRI-3.0 tables, CRECK site-saturation & Hertz–Knudsen collision ceilings, and carbon-conserving Leung–Lindstedt–Jones + LH soot aerosol sink; excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M7_DUAL_SCALE_TOW": "M7 coupled dual-scale tow + inter-tow macropore microstructure model (m7-dual-scale-tow / D3_cmt_cc2_ec06) active: zero-fitting Coindreau–Vignoles (2005) & Vignoles (2007) synchrotron CMT parameters tracking intra-tow micropores and inter-tow macropores explicitly; excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M8_LAMINATE_CRACK": "M8 pre-carbonized carbon-cloth laminate shrinkage-crack microstructure model (m8-laminate-crack) active: independently anchored crack aperture (H_c0=11.46 µm), 8% closure threshold, and anisotropic slit permeability from Lavaggi & Advani (2025/2026), Alghamdi (2013/2019), Vorel (2013), and Wittel (2003); for carbonized resin/pitch cloth laminates only, excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M7_HIGH_T_PAH_SOOT": "M7 high-temperature heavy-PAH & soot kinetics model (m7-high-t-pah-soot / P6-pure-pah) active: static CRECK CVICVD_2210 tables tracking pyrene surrogate (C₁₆H₁₀), pure PAH-dimerization nucleation, and carbon/hydrogen-conserving soot growth; excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M8_PROPANE_PAH": "M8 propane heavy-PAH & slow-CH4 bypass kinetics model (m8-propane-pah) active: static 12x10 CRECK CVICVD_2210 + GRI-3.0 tables explicitly tracking 7 gas species (including slow CH4 bypass and C16H10 heavy PAH) and pure PAH-dimerization soot nucleation (800-1450 C, 0.25-100 kPa, propane only); excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M9_METHANE_CRECK_PAH": "M9 methane 2-tier PAH & CRECK surface kinetics model (m9-methane-creck-pah) active: static 19-table CRECK CVICVD_2210 kinetics tracking 7 gas species (including C10H8 light PAH and C16H10 heavy PAH), direct C1 surface deposition, hot graphite wall radical initiation, and linear graphitic soot growth (800-1450 C, 0.25-100 kPa, methane only); excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M9_PROPANE_2TIER_PAH": "M9 propane 2-tier PAH & pyrolytic soot kinetics model (m9-propane-2tier-pah) active: static 12x10 CRECK CVICVD_2210 tables tracking 8 gas species (including slow CH4 bypass, C10H8 light PAH, and C16H10 heavy PAH), linear graphitic pyrolytic soot growth, and pressure-invariant Li (2008) edge-site H2 inhibition with basal-plane pi-pi pyrene deposition (800-1450 C, 0.25-100 kPa, propane only); excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M6_GRAPHITE_WALL": "M6 hot graphite furnace wall reaction mode (wallReactionMode=graphite-wall) active: geometry-based smooth-wall CH₄ activation and pyrocarbon wall deposition competition on FVM wall faces; excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_HIGH_T_ABOVE_1300C": "Furnace temperature exceeds 1300 °C (M6 extended 1300–1450 °C regime): gas-phase soot nucleation and hot-wall carbon depletion risk is elevated; interpret alongside high-T blind benchmarks and carbon-balance audits.",
    "WINDOW_M4_THERMAL_DANCKWERTS": "M4 thermal boundary mode (danckwerts-pid) active: Danckwerts convective inlet enthalpy, solid matrix conduction across opaque faces, hot-zone PID control, and thin-wall tube subgrid threshold aligned to wall < dx; excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M4_TEXTURE_ZHANG2002": "M4 Zhang (2002) texture-density coupling (zhang2002-h2-ch4) active: validated only for ~1050–1120 °C, 15–35 kPa methane ICVI (Jeong 2019 blind test shows HT/LT texture inversion at 1200 °C / 1.33 kPa); excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M4_MOLAR_EXPANSION": "Experimental M4 chemical molar expansion / Stefan flow (molarExpansionFlow) active: injects Darcy-percolation-gated net molar source with outer flow-species Picard coupling (~3.5× runtime; shorter residence time may shift 7.1% Vf axial fit); excluded from fixed CVI-7/1 acceptance.",
    "WINDOW_M3_KINETICS_PLUS_M4_TEXTURE": "Explicitly combining M3 kinetics with M4 Zhang (2002) texture-density coupling (exploratory trial limited to ~1050–1120 °C, 15–35 kPa methane ICVI).",
    "WINDOW_M3_KINETICS_PLUS_LEGACY_TEXTURE": "Explicitly combining M3 kinetics with legacy texture-density coupling (non-default exploratory combination; legacy texture relation underestimates PyC density in pure CH₄).",
    "WINDOW_CUSTOM_MECHANISM": "Imported gas mechanism alters homogeneous reactions; existing literature calibration windows must be re-verified.",
    "WINDOW_ANISOTROPIC_TRANSPORT": "Directional permeability and diffusivity multipliers require independent material testing.",
    "WINDOW_NON_METHANE_OR_NON_RESISTANCE": "Quantitative literature cases cover resistance-heated methane CVI only.",
    "WINDOW_TEMP_RANGE": "Furnace temperature lies outside the built-in literature case window (1070–1100 °C).",
    "WINDOW_PRESSURE_RANGE": "Total pressure lies outside the built-in literature case window (20–30 kPa).",
    "WINDOW_POROSITY_RANGE": "Initial porosity lies outside the built-in literature case window (88–93%).",
    "WINDOW_DURATION_RANGE": "Process duration exceeds the longest built-in literature case (144 h).",
    "WINDOW_3D_RESISTANCE_NO_HEATER": 'Custom 3D resistance-heating arrangement omits any role="heater" object; thermal field does not reach the process setpoint.',
}


_WINDOW_ISSUE_ZH_TO_CODE: dict[str, str] = {
    "内置文献验证采用恒定工况，分段时间表需独立验证。": "WINDOW_SCHEDULE",
    "导入几何需独立进行网格和实验验证。": "WINDOW_IMPORTED_MESH",
    "面对面辐射采用透明气体和等温炉壁，需要独立热场验证。": "WINDOW_SURFACE_RADIATION",
    "两尺度模型固定反应器气场，需验证增密反馈及平板厚度方向剖面。": "WINDOW_TWO_SCALE",
    "双孔径扩散需要孔径分布测量和独立增密实验验证。": "WINDOW_BIMODAL_PORE",
    "局部温氢饱和模型以 Li、Tang 等数据开发，含反应生成的氢气。温度修正仅在 1343–1398 K 内变化，未经独立验证。": "WINDOW_SITE_SAT_LOCAL",
    "氢气双位点模型使用 Li 径向数据开发，不是独立验证；入口 H₂/CH₄ 超过 0.5 时位点比例不再增加。": "WINDOW_SITE_SAT_FEED",
    "局部织构与热解碳密度的关系需独立测量。": "WINDOW_TEXTURE_LEGACY",
    "已启用 M3 试算微结构模型 (ts-bosanquet)：采用 Tomadakis–Sotirchos (1993) / Vignoles (2007) Table I 分离 (τ_b, τ_K) Bosanquet 扩散与 Tomadakis–Robertson (2005) 渗透率，不计入固定 CVI-7/1 验收。": "WINDOW_M3_TS_BOSANQUET",
    "已启用实验性 M3/M4 微结构模型 (rikvold-stell-ts)：采用 Rikvold–Stell (1985) / Coindreau–Vignoles (2005) 解析比表面积、TS/TR 输运与 M4-P2 逾渗一致光滑闭孔（band=0.04）；4 宏步等粗时间步建议配合 substepConservationMode 消除子步碳漂移，不计入固定 CVI-7/1 验收。": "WINDOW_M3_RIKVOLD_STELL",
    "已启用 M3 试算动力学模型 (m3-lh-saturated / F1)：采用单活性位点 Langmuir–Hinshelwood 氢抑制 (K_H2=4.0 m³/mol) 与壁面饱和 CH₄ 活化 (S_sat=2.5×10⁴ m⁻¹)，不计入固定 CVI-7/1 验收。": "WINDOW_M3_LH_SATURATED",
    "已启用 M3 试算动力学模型 (m3-lh-pathway / F4)：采用竞争单活性位点 LH 抑制 (K_H2=3.8, K_HC=2.5 m³/mol)、壁面饱和 CH₄ 活化 (S_sat=1.8×10⁴ m⁻¹) 与 Cantera GRI-3.0 1% C₂H₄ (0.2 s, y_C2H2=1.0) 碳氢守恒路径，不计入固定 CVI-7/1 验收。": "WINDOW_M3_LH_PATHWAY",
    "已启用 M6 丙烷原子守恒动力学模型 (m6-propane-pathway)：采用 CRECK C1–C3 高温均相裂解表、显式 C₂H₂ 芳构化路径及竞争单活性位点 LH 氢抑制，仅适用于丙烷气源，不计入固定 CVI-7/1 验收。": "WINDOW_M6_PROPANE_PATHWAY",
    "已启用 M6 高温/低压甲烷与烟炱动力学模型 (m6-high-t-soot)：采用等温 Cantera GRI-3.0 查表、CRECK 位点饱和与 Hertz–Knudsen 碰撞上限，以及 Leung–Lindstedt–Jones + LH 碳守恒烟炱气溶胶沉降通道，不计入固定 CVI-7/1 验收。": "WINDOW_M6_HIGH_T_SOOT",
    "已启用 M7 双尺度纤维束-束间大孔微结构模型 (m7-dual-scale-tow / D3_cmt_cc2_ec06)：基于 Coindreau–Vignoles (2005) 与 Vignoles (2007) 同步辐射 CMT 零拟合参数显式追踪束内微孔与束间大孔，不计入固定 CVI-7/1 验收。": "WINDOW_M7_DUAL_SCALE_TOW",
    "已启用 M8 一次碳化碳布层合板收缩裂纹微结构模型 (m8-laminate-crack)：基于 Lavaggi & Advani (2025/2026)、Alghamdi (2013/2019)、Vorel (2013) 与 Wittel (2003) 独立文献锚定裂纹开度 (H_c0=11.46 µm)、8% 闭孔阈值与各向异性狭缝渗透率，仅适用于炭化树脂/沥青碳布层合板，不计入固定 CVI-7/1 验收。": "WINDOW_M8_LAMINATE_CRACK",
    "已启用 M7 高温多环芳烃与炭黑动力学模型 (m7-high-t-pah-soot / P6-pure-pah)：基于 CRECK CVICVD_2210 静态查表显式追踪芘代理重芳烃 (C₁₆H₁₀)、纯 PAH 二聚成核及碳氢双守恒烟炱生长，不计入固定 CVI-7/1 验收。": "WINDOW_M7_HIGH_T_PAH_SOOT",
    "已启用 M8 丙烷重芳烃与慢甲烷旁路动力学模型 (m8-propane-pah)：基于 CRECK CVICVD_2210 静态 12×10 查表与 GRI-3.0 显式追踪 7 组分（含 CH₄ 慢旁路与 C₁₆H₁₀ 重芳烃）及纯 PAH 二聚炭黑成核（800–1450 °C、0.25–100 kPa），仅适用于丙烷气源，不计入固定 CVI-7/1 验收。": "WINDOW_M8_PROPANE_PAH",
    "已启用 M9 甲烷双层多环芳烃与 CRECK 表面动力学模型 (m9-methane-creck-pah)：基于 CRECK CVICVD_2210 静态 19 组查表与原始表面机理显式追踪 7 组分（含 C₁₀H₈ 轻芳烃与 C₁₆H₁₀ 重芳烃）、直接 C1 表面沉积、热石墨壁面自由基引发及线性石墨烟炱生长（800–1450 °C、0.25–100 kPa），仅适用于甲烷气源，不计入固定 CVI-7/1 验收。": "WINDOW_M9_METHANE_CRECK_PAH",
    "已启用 M9 丙烷双层多环芳烃与热解烟炱动力学模型 (m9-propane-2tier-pah)：基于 CRECK CVICVD_2210 静态 12×10 查表显式追踪 8 组分（含 CH₄ 慢旁路、C₁₀H₈ 轻芳烃与 C₁₆H₁₀ 重芳烃）、线性石墨热解烟炱生长及压力无关 Li (2008) 边位氢抑制与基面 π-π 芘沉积（800–1450 °C、0.25–100 kPa），仅适用于丙烷气源，不计入固定 CVI-7/1 验收。": "WINDOW_M9_PROPANE_2TIER_PAH",
    "已启用 M6 热石墨炉壁非均相反应 (wallReactionMode=graphite-wall)：仅依据 FVM 边界几何面积引入光滑石墨壁面活化与热解碳壁面沉积竞争，不计入固定 CVI-7/1 验收。": "WINDOW_M6_GRAPHITE_WALL",
    "炉温高于 1300 °C（1300–1450 °C M6 高温扩展区），烟炱成核与热炉壁碳消耗风险显著升高，需结合高温盲测与碳守恒审计解释。": "WINDOW_HIGH_T_ABOVE_1300C",
    "已启用 M4 热边界模式 (danckwerts-pid)：采用 Danckwerts 入口对流焓边界、不透明界面基体导热及热区控温 PID（并将薄壁圆筒 subgrid 阈值对齐至 wall < dx），不计入固定 CVI-7/1 验收。": "WINDOW_M4_THERMAL_DANCKWERTS",
    "已启用 M4 Zhang (2002) 织构-密度耦合模型 (zhang2002-h2-ch4)：仅验证适用于 ~1050–1120 °C、15–35 kPa 的中温中压甲烷 ICVI 窗口（Jeong 2019 盲测在 1200 °C / 1.33 kPa 低压高温下存在 HT/LT 织构反转），不计入固定 CVI-7/1 验收。": "WINDOW_M4_TEXTURE_ZHANG2002",
    "已启用实验性 M4 化学摩尔膨胀 / Stefan 流 (molarExpansionFlow)：在连续性方程注入 Darcy-逾渗门控的净摩尔源项并执行外层流场-组分 Picard 耦合（耗时约增加 3.5×，且停留时间缩短可能改变 7.1% Vf 轴向拟合），不计入固定 CVI-7/1 验收。": "WINDOW_M4_MOLAR_EXPANSION",
    "已显式叠加 M3 动力学与 M4 Zhang (2002) 织构-密度耦合（探索性试算，仅限 ~1050–1120 °C, 15–35 kPa 甲烷 ICVI 窗口）。": "WINDOW_M3_KINETICS_PLUS_M4_TEXTURE",
    "已显式叠加 M3 动力学与织构-密度耦合（非默认组合，仅用于探索性试算；现有织构关系在纯 CH₄ 工况下会低估热解碳密度）。": "WINDOW_M3_KINETICS_PLUS_LEGACY_TEXTURE",
    "导入机理改变了均相反应，现有文献标定窗口需要重新验证。": "WINDOW_CUSTOM_MECHANISM",
    "定向渗透率和扩散倍率需要独立材料试验校验。": "WINDOW_ANISOTROPIC_TRANSPORT",
    "定量案例覆盖电阻加热下的甲烷 CVI。": "WINDOW_NON_METHANE_OR_NON_RESISTANCE",
    "炉温超出文献案例 1070–1100 °C。": "WINDOW_TEMP_RANGE",
    "总压超出文献案例 20–30 kPa。": "WINDOW_PRESSURE_RANGE",
    "初始孔隙率超出文献案例 88–93%。": "WINDOW_POROSITY_RANGE",
    "运行时长超出文献案例最长 144 h。": "WINDOW_DURATION_RANGE",
    '三维电阻加热自定义装配缺少 role="heater" 加热体，温场未达到工艺设定温度。': "WINDOW_3D_RESISTANCE_NO_HEATER",
}


def _format_window_issue_en(code: str, params: Mapping[str, Any], fallback: str = "") -> str:
    if code == "WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW":
        por = float(params.get("initialPorosityPct", 0.0))
        return (
            f"Initial porosity ({por:.1f}%) exceeds 45%, outside the pre-carbonized cloth-laminate scope of "
            "m8-laminate-crack (~12-35%); use rikvold-stell-ts or m7-dual-scale-tow for raw carbon felts, "
            "foams, or un-impregnated 2.5D/3D tow preforms."
        )
    if code == "WINDOW_M3_FIBER_ORIENTATION":
        orient = params.get("orientation", "")
        return f"M3 microstructure uses directional fiber orientation tensor ({orient}); verify independently against preform layup or winding structure."
    if code == "WINDOW_M4_SUBSTEP_CONSERVATION":
        mode = params.get("mode", "")
        return (
            f"M4 substep conservation mode ({mode}) active: reconciles outlet carbon flux against solid deposition increments "
            "during macro-step substepping while preserving instantaneous species PDE residuals; excluded from fixed CVI-7/1 acceptance."
        )
    if code == "WINDOW_M10_BUOYANCY":
        mode = params.get("mode", "")
        return (
            f"M10 thermal buoyancy convection mode ({mode}) active: introduces volume-weighted reference-density "
            "gravity buoyancy source in momentum and two-way damped (u, T) outer coupling; excluded from fixed CVI-7/1 acceptance."
        )
    if code == "WINDOW_M10_AXIAL_WALL_PROFILE":
        mode = params.get("mode", "off")
        tin = float(params.get("inletGasTempC", 26.85))
        return (
            f"M10 explicit inlet preheat / axial wall temperature profile active ({mode}, inlet gas {tin:g} °C); "
            "excluded from fixed CVI-7/1 acceptance."
        )
    if code == "WINDOW_M10_OVERCOAT_CRUST":
        model = params.get("model", "external-crust")
        return (
            f"M10 post-closure external overcoat crust tracking active ({model}): tracks external pyrocarbon crust using "
            "cut-cell external area, W1 closed-pore exposure weight, and gas-porous diffusion choke gate; excluded from fixed CVI-7/1 acceptance."
        )
    if code in _WINDOW_ISSUE_EN:
        return _WINDOW_ISSUE_EN[code]
    return fallback


_ACCURACY_STATEMENTS_EN: dict[str, str] = {
    "multi-factor-calibrated": "Results use jointly inverted parameters. Fitting quality and local identifiability do not constitute independent blind validation.",
    "single-factor-calibrated": "Results use a single heterogeneous kinetic multiplier fitted to paper/experimental data; interpret quantitatively only within a similar process window.",
    "manual-adjusted-unvalidated": "The deposition kinetic multiplier was adjusted manually and has not been calibrated to experimental data; do not present outputs as quantitative experimental reproductions.",
    "uncalibrated-nominal-model": "Results use nominal kinetic parameters; suitable for trend, uniformity, and sensitivity analysis rather than absolute experimental mass-gain or density ground truth.",
}

_REQUIRED_FOR_PAPER_EN: list[str] = [
    "Furnace and loading geometry, carbon felt dimensions, and initial bulk density",
    "Temperature, pressure, precursor mole fraction, carrier gas, standard flow rate, and any pulsing or pressure schedule",
    "Transient mass-gain curve or at least endpoint density / porosity",
    "Standard gas-flow basis (STP) definition and paper unit conversions",
]


def _format_solver_warning_en(code: str, params: Mapping[str, Any], fallback: str = "") -> str:
    if code == "SOLVER_ISOTHERMAL_CONTROL":
        return "Isothermal control: prescribed uniform temperature throughout domain including inlet; energy equation and heater power were not solved."
    if code == "SOLVER_3D_RESISTANCE_NO_HEATER":
        return 'Custom 3D resistance-heating arrangement omits any role="heater" object; the preform remains near ambient temperature with negligible reaction/deposition. Add a heater tube or heating element.'
    if code == "SOLVER_AXISYMMETRIC_REDUCTION":
        ids = params.get("ids") or []
        total = int(params.get("totalCount") or len(ids))
        names = ", ".join(str(x) for x in ids[:4])
        if total > 4:
            names += f" ({total} total)"
        return f"Axisymmetric reduced model omitted non-axisymmetric discrete fixtures/heaters: {names}; Auto mode does not apply this approximation."
    if code == "SOLVER_SUBCELL_STRIP":
        depth = float(params.get("depthMm", 0.0))
        return f"Surface de-crust depth ({depth:g} mm) is below grid resolution; applied equivalent proportional stripping on surface porous cells."
    if code == "SOLVER_BUOYANCY_HIGH_RA_UNSTEADY":
        ra = float(params.get("rayleighNumber", 0.0))
        return (
            f"High-Rayleigh-number thermal buoyancy convection (Ra={ra:.2e} > 1e6) exhibits unsteady tendency; "
            "steady outer (u, T) coupling did not fully converge."
        )
    # Legacy fallback regex
    if fallback == "等温对照：全域含入口指定温度，未求解能量方程或加热功率":
        return _format_solver_warning_en("SOLVER_ISOTHERMAL_CONTROL", {})
    m_buoy = re.match(r"^高瑞利数热浮力对流 \(Ra=([0-9.eE+\-]+) > 1e6\) 呈非定常倾向，稳态外循环未完全收敛$", fallback)
    if m_buoy:
        return _format_solver_warning_en("SOLVER_BUOYANCY_HIGH_RA_UNSTEADY", {"rayleighNumber": float(m_buoy.group(1))})
    m_strip = re.match(r"^表层去积碳深度 ([0-9.]+) mm 小于网格分辨尺度，已按表层单元体积比例等效剥离$", fallback)
    if m_strip:
        return _format_solver_warning_en("SOLVER_SUBCELL_STRIP", {"depthMm": float(m_strip.group(1))})
    m_red = re.match(r"^轴对称降阶模型省略非轴对称离散工装/加热管：(.+?)；自动模式不会进行这种近似$", fallback)
    if m_red:
        names = re.sub(r" 等 (\d+) 件$", r" (\1 total)", m_red.group(1))
        return f"Axisymmetric reduced model omitted non-axisymmetric discrete fixtures/heaters: {names}; Auto mode does not apply this approximation."
    return fallback


def _localize_soot_risk_en(soot: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(soot)
    rec = str(out.get("recommendation") or "")
    level = str(out.get("level") or "low")
    if rec == "当前工况气相炭黑风险极低。":
        out["recommendation"] = "Negligible gas-phase soot nucleation risk under current operating conditions."
    elif level == "high":
        out["recommendation"] = (
            "Elevated gas-phase soot/tar nucleation risk: consider lowering furnace temperature by 20–40 °C, "
            "reducing total pressure, or increasing carrier/H₂ dilution to shorten residence time."
        )
    elif level == "moderate":
        out["recommendation"] = (
            "Moderate gas-phase PAH enrichment detected: monitor high-temperature dead zones and exhaust duct coking."
        )
    else:
        out["recommendation"] = "Gas-phase residence time and T/P window are well matched; soot nucleation risk is low."
    return out


# ---------------------------------------------------------------------------
# 3. Literature Catalog, Benchmarks, Calibration, Twin, Jobs & OpenFOAM Tables
# ---------------------------------------------------------------------------

_BENCHMARKS_NOTE_EN = (
    "These are literature envelope/trend benchmarks and endpoint proxy cases rather than strict raw-data reproductions; "
    "strict reproduction requires paper geometry, operating conditions, mass-gain curves, and calibration."
)

_LI2008_KNOWN_GAP_EN = (
    "Same research lineage as Li (2006). Annular gap dimensions, end-face sealing, and thermal profile are proxy assumptions "
    "rather than measured boundaries. Fig. 7 reports quartered slices of a single specimen rather than a 4-layer charge; "
    "layer 2 at 30 h has no discernible experimental symbols. Digitized values are not raw tabular data."
)

_FLOW_SENSITIVITY_ASSUMPTION_EN = (
    "Paper residence time is reported, but reactor tube geometry/flow cannot be uniquely reconstructed; "
    "shown here is endpoint error sensitivity to ±50% flow."
)

_LITERATURE_ENVELOPES_EN: dict[str, dict[str, str]] = {
    "benzinger1999-methane-felt-envelope": {
        "title": "Benzinger & Hüttinger (1999) Methane CVI Carbon Felt Endpoint Envelope",
        "use": "Broad physical envelope check only; original reactor geometry, flow rate, loading orientation, and complete mass-gain curve are missing and cannot serve as a strict paper reproduction.",
    },
    "hu2022-ecvi-rate-envelope": {
        "title": "Hu et al. (2022) Direct-Resistance E-CVI Initial Rate & Activation Energy",
        "use": "Temperature-trend sanity check for direct-resistance E-CVI mode only; not convertible to isothermal ICVI bulk densification.",
    },
}

_LI2006_GAP_EN = (
    "Fig. 7 reports only 120 h radial density curves; target porosity is back-calculated by approximate volume averaging of open symbols rather than tabular paper values. "
    "The historical proxy scales feed over a nominal Ø40 × 40 mm felt and 5 mm annulus rather than measured Fig. 5 dimensions, and the discretized inlet is not a full annulus. "
)

_QUANTITATIVE_GAPS_EN: dict[str, str] = {
    "benzinger1999-felt-i": "Accessible abstract reports endpoint, specimen diameter/thickness, and residence time, but omits reactor dimensions needed for unique flow conversion; flow=5 SLM is an engineering proxy.",
    "benzinger1999-felt-ii": "Unique reactor geometry/flow is missing; coupled H₂ inhibition and pore-mouth closure prevent treating a single kineticScale as universal across conditions.",
    "benzinger1999-felt-iii": "External surface deposition occurs near the end of pure-CH₄ runs; endpoint checks validate timescale only, not the full transient curve.",
    "tang2018-felt-transient": "Curve points are digitized from Fig. 8 with image-reading uncertainty; paper states residence time but omits graphite tube ID/length and exact holder passage area; 50×100 mm, 0.5 SLM, and bottom graphite support are transparent proxies from Fig. 1.",
    "li2006-felt-h2-0kpa": _LI2006_GAP_EN + "Total flow at 20 kPa is ~0.752 SLM.",
    "li2006-felt-h2-4kpa": _LI2006_GAP_EN + "Total flow at 24 kPa is ~0.902 SLM.",
    "li2006-felt-h2-10kpa": _LI2006_GAP_EN + "Total flow at 30 kPa is ~1.128 SLM.",
}

_CONTEXTUAL_PAPERS_EN: dict[str, dict[str, Any]] = {
    "coindreau2005-cmt": {
        "sourceLocation": "§2.1, §4.1, Table 1",
        "use": "Bulk porosity is gravimetric while local CMT porosity comes from X-ray microtomography segmentation. CC1 and CC2 are sampled at different depths, not a single-specimen time series.",
    },
    "kim2021-industrial-icvi": {
        "use": "Multi-layer industrial furnace non-crimp fabric/felt preforms. Abstract compares mean density; spatial evolution is simulated rather than per-layer measured ground truth.",
    },
    "zhang2002-cvi-felt-conditions": {
        "use": "Checks operating-window coverage and core-to-surface densification trends; accessible abstract lacks sufficient endpoint numbers for quantitative scoring.",
    },
    "zhang2006-surface-area-ratio": {
        "use": "Constrains fiber radius / specific surface area (A/V) coupling with permeability and deposition; abstract lacks auditable density tables.",
    },
    "zhou2024-industrial-geometry": {
        "use": "Industrial cylinder optimization percentages come from CFD simulation; §2.3 Fig. 4 experimental comparison reuses Tang (2018) rather than new large-tube measurements.",
    },
    "wang2021-needled-blocks": {
        "paper": "Wang Mengqian et al., Materials Science & Technology (China) 29(4) (2021) 25–32",
        "sourceLocation": "§1, §2.1 Figs. 3–5 experimental text",
        "conditionsPatch": {"gas": "92% CH4, 5% C2H6, 3% C3H8 (per §1)"},
        "use": "Needled bar specimens rather than multi-layer racks. Mixed hydrocarbon feed and flow channel must be reconstructed; open porosity differs from total porosity and axial range is not a point profile.",
    },
    "li2015-thermal-gradient": {
        "paper": "Li Yan et al., Journal of Inorganic Materials 30(2) (2015) 153–158",
        "sourceLocation": "Abstract and Fig. 1 caption",
        "conditionsPatch": {"process": "Integral carbon felt TG-CVI"},
        "wallProfileMap": {"两边高中间低": "High at edges, low at center", "均匀": "Uniform"},
        "use": "Thermal-gradient CVI with independent inner/outer wall temperature control; cannot be scored with a default isothermal tube without reconstructing thermal boundaries.",
    },
    "goujard2004-channel-stack": {
        "paper": "Goujard et al., Patent Publication US20040071877A1",
        "sourceLocation": "[0103], [0123]–[0133], Tests 1–5",
        "conditionsPatch": {"gas": "CH4 / C3H8 mixture"},
        "use": "23-layer central-channel annular stack (exceeds built-in 12-layer cap); mixed gas and bypass tooling differ from defaults, and mean relative density is not per-layer absolute density.",
    },
}

_CALIBRATION_WARNINGS_EN: dict[str, str] = {
    "单参数 kineticScale 只能在相近炉型、温度、压力、流量和碳毡结构内使用，不能外推为通用动力学常数": "Single-parameter kineticScale applies only within a similar furnace, temperature, pressure, flow, and felt structure; do not extrapolate as a universal kinetic constant.",
    "若论文缺少炉膛/装填尺寸、流量换算、初始密度和增重曲线，拟合结果会吸收几何与边界条件误差": "When paper reactor/loading dimensions, flow basis, initial density, or mass-gain curves are missing, the fit absorbs geometric and boundary errors.",
    "标定使用快速网格代理时，应再用 standard/fine 网格做一次正向验证": "When calibrating with a fast-grid surrogate, run a forward verification pass on the standard or fine mesh.",
    "本次逆演默认使用 fast 网格与最多 4 个双向耦合步，属于工程标定而非高保真参数辨识": "This inversion defaulted to the fast grid with at most 4 two-way coupled steps (engineering calibration, not high-fidelity parameter identification).",
    "残差仍过大：优先核对论文单位、总流量是否为标况、样品几何、保温时间和是否含氢气": "Residuals remain large: verify paper units, STP gas-flow basis, specimen geometry, hold duration, and any H₂ dilution first.",
}

_CALIBRATION_SURROGATE_RE = re.compile(
    r"^fast 网格无法解析当前碳毡，逆演已自动改用 (.+?) 网格；仍建议做一次独立正向网格收敛检查$"
)

_MODEL_MEANING_ZH: dict[str, Any] = {
    "fittedParameter": "多相表面沉积动力学倍率 (kineticScale)",
    "notFitted": ["活化能", "气相裂解速率", "有效扩散率关联式", "反应器入口几何"],
    "validity": "单工况窗口反演估计值",
}

_BLIND_NOTE_ZH = (
    "只读独立国际期刊盲测集（8 组数据集、55 个工况、138 个空间测点）。"
    "严格不计入 CVI-7/1 固定验收，也不参与任何反演拟合；全部算例仅使用冻结名义模型（kineticScale=1.0，M1 自适应收敛）。"
)

_BLIND_PRESET_LABELS_ZH: dict[str, str] = {
    "legacy": "冻结传统基线 (M1 自适应)",
    "ts-bosanquet": "冻结 TS-Bosanquet + 传统动力学 (M1 自适应)",
    "rikvold-stell-ts": "冻结 Rikvold-Stell-TS + 传统动力学 (M1 自适应)",
    "m3-lh-saturated": "冻结 TS-Bosanquet + M3 LH-Saturated F1 (M1 自适应)",
    "m3-lh-pathway": "冻结 TS-Bosanquet + M3 LH-Pathway F4 (M1 自适应)",
    "m6-propane-pathway": "冻结 TS-Bosanquet + M6 丙烷路径 (M1 自适应)",
    "m6-high-t-soot": "冻结 TS-Bosanquet + M6 高温烟炱 (M1 自适应)",
    "m6-high-t-soot-wall": "冻结 TS-Bosanquet + M6 高温烟炱 + 石墨炉壁 (M1 自适应)",
    "m7-dual-scale-propane": "冻结 M7 双尺度纤维束 + M6 丙烷路径 (M1 自适应)",
    "m7-dual-scale-methane": "冻结 M7 双尺度纤维束 + M3 LH-Pathway F4 (M1 自适应)",
    "m7-high-t-pah-soot": "冻结 TS-Bosanquet + M7 高温多环芳烃烟炱 (M1 自适应)",
    "m7-high-t-pah-soot-wall": "冻结 TS-Bosanquet + M7 高温多环芳烃烟炱 + 石墨炉壁 (M1 自适应)",
    "m8-propane-pah": "冻结 TS-Bosanquet + M8 丙烷重芳烃烟炱 (M1 自适应)",
    "m8-dual-scale-propane-pah": "冻结 M7 双尺度纤维束 + M8 丙烷重芳烃烟炱 (M1 自适应)",
    "m8-dual-scale-propane-pah-wall": "冻结 M7 双尺度纤维束 + M8 丙烷重芳烃烟炱 + 石墨炉壁 (M1 自适应)",
    "m8-laminate-methane": "冻结 M8 层合板裂纹 + M3 LH-Pathway F4 (M1 自适应)",
    "m8-laminate-propane-pah": "冻结 M8 层合板裂纹 + M8 丙烷重芳烃烟炱 (M1 自适应)",
    "m9-methane-creck-pah": "冻结 TS-Bosanquet + M9 甲烷双层多环芳烃 CRECK (M1 自适应)",
    "m9-methane-creck-pah-wall": "冻结 TS-Bosanquet + M9 甲烷双层多环芳烃 CRECK + 石墨炉壁 (M1 自适应)",
    "m9-propane-2tier-pah": "冻结 TS-Bosanquet + M9 丙烷双层多环芳烃 (M1 自适应)",
    "m9-dual-scale-propane-2tier-pah": "冻结 M7 双尺度纤维束 + M9 丙烷双层多环芳烃 (M1 自适应)",
    "m9-dual-scale-propane-2tier-pah-wall": "冻结 M7 双尺度纤维束 + M9 丙烷双层多环芳烃 + 石墨炉壁 (M1 自适应)",
    "m9-laminate-propane-2tier-pah": "冻结 M8 层合板裂纹 + M9 丙烷双层多环芳烃 (M1 自适应)",
    "m10-methane-creck-pah-wall-overcoat": "冻结 TS-Bosanquet + M9 甲烷双层多环芳烃 CRECK + 石墨炉壁 + M10 外表面结壳 (M1 自适应)",
    "m10-dual-scale-propane-2tier-pah-wall-overcoat": "冻结 M7 双尺度纤维束 + M9 丙烷双层多环芳烃 + 石墨炉壁 + M10 外表面结壳 (M1 自适应)",
    "m10-laminate-propane-2tier-pah-overcoat": "冻结 M8 层合板裂纹 + M9 丙烷双层多环芳烃 + M10 外表面结壳 (M1 自适应)",
}

_BLIND_GAP_DETAIL_ZH: dict[str, str] = {
    "blind_cases": "累计 55 个可复现盲测工况（38 个严格独立实验室，跨 6 家实验室；剔除 Al2O3/泡沫压力测试后为 36 个纤维预制体工况；另含 7 个 Sohda 1998 同实验室环隙缩放工况）。",
    "spatial_readings": "累计 138 个空间测点（86 个纤维预制体内部测点 + 52 个 Sohda 1997/1998 环隙壁面测点）。",
    "propane_cases": "丙烷 (C3H8) 盲测覆盖从 0 增至 15 个定量工况（跨法国 CNRS/LCTS 与韩国 KRICT/KAIST 2 家独立实验室）。",
    "multilayer_furnace": "仍存在缺口：公开同行评审文献中尚无附完整炉膛几何与逐层实测密度表的多层料架原始实验数据。",
    "large_tube_experimental": "中试尺度达标（3/3，意大利 ENEA burgio2014-enea-pilot-methane，Ø300 mm × H700 mm，6 个表列内外纤维 PyC 速率，digitizedFlag=false）；须明示局限：试样尺寸与初始孔隙率引用自 ECCM15 2012 文献 [10]，且图 6 为氦比重骨架密度而非体积密度。",
    "industrial_blind": "仍存在缺口：公开盲测集覆盖实验室至中试尺度（Ø22–300 mm），尚缺多炉批工业级体积密度留出集，需通过合作工厂真实多炉次数据（/api/calibrate/multi 留出集）补齐。",
}

_LAYOUT_ZH_TO_EN: dict[str, str] = {
    "错层料架": "Staggered Rack",
    "竖直圆筒": "Vertical Tube",
    "通道式": "Channel",
    "同心环": "Annular",
    "叠层": "Stack",
    "单块": "Single",
    "料架": "Rack",
    "碳毡": "Carbon Felt",
}
_LAYOUT_ZH_TO_EN_SORTED: tuple[tuple[str, str], ...] = tuple(
    sorted(_LAYOUT_ZH_TO_EN.items(), key=lambda kv: len(kv[0]), reverse=True)
)


def _localize_interpretation_en(payload: Mapping[str, Any]) -> str:
    code = payload.get("interpretationCode")
    tb = payload.get("thermalBoundaryMode", "legacy")
    sc = payload.get("substepConservationMode", "legacy-frozen")
    tdm = payload.get("textureDensityModel", "legacy")
    tdc = bool(payload.get("textureDensityCoupling", False))
    mef = bool(payload.get("molarExpansionFlow", False))
    mm = payload.get("microstructureModel", "legacy")
    km = payload.get("kineticsModel", "legacy")
    wm = payload.get("wallReactionMode", "off")
    bm = payload.get("buoyancyMode", "legacy")
    om = payload.get("overcoatModel", "off")
    fo = payload.get("fiberOrientation", "isotropic")
    icm = payload.get("inletControlMode", "flow")
    scm = payload.get("speciesConvergenceMode", "fixed")
    hss = payload.get("hydrogenSiteSaturation", False)

    is_m10 = (code == "BENCHMARK_INTERP_M10_TRIAL") or (bm != "legacy" or om != "off")
    if is_m10:
        parts: list[str] = []
        if bm != "legacy":
            parts.append(f"buoyancy={bm}")
        if om != "off":
            parts.append(f"overcoat={om}")
        if mm != "legacy":
            parts.append(f"microstructure={mm}")
        if km != "legacy":
            parts.append(f"kinetics={km}")
        if wm != "off":
            parts.append(f"wallReaction={wm}")
        if fo != "isotropic":
            parts.append(f"orientation={fo}")
        if tb != "legacy":
            parts.append(f"thermal={tb}")
        if sc != "legacy-frozen":
            parts.append(f"substep={sc}")
        if tdm != "legacy":
            parts.append(f"texture={tdm}")
        elif tdc:
            parts.append("textureCoupling=legacy")
        if mef:
            parts.append("molarExpansion=on")
        return (
            f"M10 candidate physics trial ({', '.join(parts)}), excluded from fixed CVI-7/1 acceptance; "
            "comparative metrics are reported in developmentMetrics only."
        )
    is_m9 = (code == "BENCHMARK_INTERP_M9_TRIAL") or (km in ("m9-methane-creck-pah", "m9-propane-2tier-pah"))
    if is_m9:
        parts: list[str] = []
        if mm != "legacy":
            parts.append(f"microstructure={mm}")
        if km != "legacy":
            parts.append(f"kinetics={km}")
        if wm != "off":
            parts.append(f"wallReaction={wm}")
        if fo != "isotropic":
            parts.append(f"orientation={fo}")
        if tb != "legacy":
            parts.append(f"thermal={tb}")
        if sc != "legacy-frozen":
            parts.append(f"substep={sc}")
        if tdm != "legacy":
            parts.append(f"texture={tdm}")
        elif tdc:
            parts.append("textureCoupling=legacy")
        if mef:
            parts.append("molarExpansion=on")
        return (
            f"M9 candidate physics trial ({', '.join(parts)}), excluded from fixed CVI-7/1 acceptance; "
            "comparative metrics are reported in developmentMetrics only."
        )
    is_m8 = (code == "BENCHMARK_INTERP_M8_TRIAL") or (mm == "m8-laminate-crack" or km == "m8-propane-pah")
    if is_m8:
        parts: list[str] = []
        if mm != "legacy":
            parts.append(f"microstructure={mm}")
        if km != "legacy":
            parts.append(f"kinetics={km}")
        if wm != "off":
            parts.append(f"wallReaction={wm}")
        if fo != "isotropic":
            parts.append(f"orientation={fo}")
        if tb != "legacy":
            parts.append(f"thermal={tb}")
        if sc != "legacy-frozen":
            parts.append(f"substep={sc}")
        if tdm != "legacy":
            parts.append(f"texture={tdm}")
        elif tdc:
            parts.append("textureCoupling=legacy")
        if mef:
            parts.append("molarExpansion=on")
        return (
            f"M8 candidate physics trial ({', '.join(parts)}), excluded from fixed CVI-7/1 acceptance; "
            "comparative metrics are reported in developmentMetrics only."
        )
    is_m7 = (code == "BENCHMARK_INTERP_M7_TRIAL") or (mm == "m7-dual-scale-tow" or km == "m7-high-t-pah-soot")
    if is_m7:
        parts: list[str] = []
        if mm != "legacy":
            parts.append(f"microstructure={mm}")
        if km != "legacy":
            parts.append(f"kinetics={km}")
        if wm != "off":
            parts.append(f"wallReaction={wm}")
        if fo != "isotropic":
            parts.append(f"orientation={fo}")
        if tb != "legacy":
            parts.append(f"thermal={tb}")
        if sc != "legacy-frozen":
            parts.append(f"substep={sc}")
        if tdm != "legacy":
            parts.append(f"texture={tdm}")
        elif tdc:
            parts.append("textureCoupling=legacy")
        if mef:
            parts.append("molarExpansion=on")
        return (
            f"M7 candidate physics trial ({', '.join(parts)}), excluded from fixed CVI-7/1 acceptance; "
            "comparative metrics are reported in developmentMetrics only."
        )
    is_m6 = (code == "BENCHMARK_INTERP_M6_TRIAL") or (km == "m6-high-t-soot" or wm != "off")
    if is_m6:
        parts: list[str] = []
        if km != "legacy":
            parts.append(f"kinetics={km}")
        if wm != "off":
            parts.append(f"wallReaction={wm}")
        if mm != "legacy":
            parts.append(f"microstructure={mm}")
        if fo != "isotropic":
            parts.append(f"orientation={fo}")
        if tb != "legacy":
            parts.append(f"thermal={tb}")
        if sc != "legacy-frozen":
            parts.append(f"substep={sc}")
        if tdm != "legacy":
            parts.append(f"texture={tdm}")
        elif tdc:
            parts.append("textureCoupling=legacy")
        if mef:
            parts.append("molarExpansion=on")
        return (
            f"M6 candidate physics trial ({', '.join(parts)}), excluded from fixed CVI-7/1 acceptance; "
            "comparative metrics are reported in developmentMetrics only."
        )
    is_m4 = (code == "BENCHMARK_INTERP_M4_TRIAL") or (
        tb != "legacy" or sc != "legacy-frozen" or tdc or tdm != "legacy" or mef
    )
    if is_m4:
        parts: list[str] = []
        if tb != "legacy":
            parts.append(f"thermal={tb}")
        if sc != "legacy-frozen":
            parts.append(f"substep={sc}")
        if tdm != "legacy":
            parts.append(f"texture={tdm}")
        elif tdc:
            parts.append("textureCoupling=legacy")
        if mef:
            parts.append("molarExpansion=on")
        if mm != "legacy":
            parts.append(f"microstructure={mm}")
        if km != "legacy":
            parts.append(f"kinetics={km}")
        if fo != "isotropic":
            parts.append(f"orientation={fo}")
        return (
            f"M4 candidate physics trial ({', '.join(parts)}), excluded from fixed CVI-7/1 acceptance; "
            "comparative metrics are reported in developmentMetrics only."
        )
    if code == "BENCHMARK_INTERP_M3_TRIAL" or (mm != "legacy" or km != "legacy" or fo != "isotropic"):
        parts = []
        if mm != "legacy":
            parts.append(f"microstructure={mm}")
        if km != "legacy":
            parts.append(f"kinetics={km}")
        if fo != "isotropic":
            parts.append(f"orientation={fo}")
        return (
            f"M3 candidate physics trial ({', '.join(parts)}), excluded from fixed CVI-7/1 acceptance; "
            "comparative metrics are reported in developmentMetrics only."
        )
    if code == "BENCHMARK_INTERP_VELOCITY_TRIAL" or icm != "flow":
        return (
            "Inlet velocity-control trial, excluded from fixed CVI-7/1 acceptance; "
            "inspect nominal area, open grid area, and effective flow in the boundary consistency audit table."
        )
    if code == "BENCHMARK_INTERP_ADAPTIVE_LOCAL_SAT" or (scm == "adaptive" and hss == "local"):
        return (
            "Local temperature-hydrogen saturation combined with adaptive nonlinear species convergence; "
            "this is an in-sample and numerical convergence trial, excluded from fixed CVI-7/1 acceptance and independent validation."
        )
    if code == "BENCHMARK_INTERP_ADAPTIVE_FEED_SAT" or (scm == "adaptive" and bool(hss)):
        return (
            "Feed hydrogen two-site candidate combined with adaptive nonlinear species convergence; "
            "this is an in-sample and numerical convergence trial, excluded from fixed CVI-7/1 acceptance and independent validation."
        )
    if code == "BENCHMARK_INTERP_ADAPTIVE" or scm == "adaptive":
        return (
            "Nonlinear adaptive species convergence trial, excluded from fixed CVI-7/1 acceptance; "
            "review per-step convergence diagnostics and high-iteration references for numerical stability."
        )
    if code == "BENCHMARK_INTERP_LOCAL_SAT" or hss == "local":
        return (
            "Local temperature-hydrogen saturation model was developed on Li and Tang data; "
            "this is an in-sample trial, excluded from fixed acceptance and independent validation."
        )
    if code == "BENCHMARK_INTERP_FEED_SAT" or bool(hss):
        return (
            "Hydrogen two-site candidate model was developed on Li radial data; "
            "this is an in-sample trial, excluded from fixed acceptance and independent validation."
        )
    return (
        "This is a cross-paper / cross-condition endpoint proxy benchmark rather than a strict raw-data reproduction; "
        "large discrepancies indicate remaining physics gaps in timescale, H₂ inhibition, flow penetration, or geometric boundaries."
    )


def _localize_openfoam_dict_en(of_dict: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(of_dict)
    mode = str(out.get("mode") or "")
    if mode == "remote":
        out["message"] = f"Remote OpenFOAM compute worker configured ({out.get('workerUrl')})"
    elif mode == "native":
        out["message"] = f"Local native OpenFOAM solver detected ({out.get('binary')})"
    elif mode == "docker":
        out["message"] = f"Local OpenFOAM production Docker image detected ({out.get('image')})"
    elif mode == "unavailable":
        img = out.get("image") or "cvi-lab-openfoam:latest"
        out["message"] = (
            f"No OpenFOAM Docker image ({img}) or remote worker detected; run "
            f"`docker build -f Dockerfile.openfoam -t {img} .`, set CVI_OPENFOAM_WORKER_URL, or export a case archive"
        )
    return out


def _localize_job_title_en(title: str) -> str:
    text = str(title)
    text = text.replace("网格收敛 · ", "Mesh Convergence · ")
    text = text.replace("不确定度 · ", "Uncertainty · ")
    text = text.replace("Pareto 优化 · ", "Pareto Optimization · ")
    for zh_l, en_l in _LAYOUT_ZH_TO_EN_SORTED:
        text = text.replace(zh_l, en_l + " ")
    text = re.sub(r"\s+(\d+)层", r" \1L", text)
    text = re.sub(r"(\d+)层", r"\1L", text)
    text = re.sub(r"  +", " ", text).strip()
    return text


def _localize_boundary_audit_en(audit: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(audit)
    warnings = list(out.get("warnings") or [])
    entries = out.get("warningEntries")
    if isinstance(entries, list) and len(entries) == len(warnings):
        out["warnings"] = [
            _format_boundary_warning_en(str(e.get("code", "")), e.get("params") or {}, w)
            for e, w in zip(entries, warnings)
        ]
    elif warnings:
        out["warnings"] = [_translate_boundary_warning_regex_en(str(w)) for w in warnings]
    return out


def _localize_validation_en(val: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(val)
    q_status = str(out.get("quantitativeStatus") or "uncalibrated-nominal-model")
    stmt = _ACCURACY_STATEMENTS_EN.get(q_status, _ACCURACY_STATEMENTS_EN["uncalibrated-nominal-model"])
    issues = list(out.get("windowIssues") or [])
    entries = out.get("windowIssueEntries")
    if isinstance(entries, list) and len(entries) == len(issues):
        out["windowIssues"] = [
            _format_window_issue_en(str(e.get("code", "")), e.get("params") or {}, msg)
            for e, msg in zip(entries, issues)
        ]
    elif issues:
        # Fallback translation for legacy persisted payloads without windowIssueEntries
        en_issues: list[str] = []
        for msg in issues:
            s = str(msg)
            static_code = _WINDOW_ISSUE_ZH_TO_CODE.get(s)
            if static_code is not None:
                en_issues.append(_WINDOW_ISSUE_EN[static_code])
                continue
            m_fo = re.match(r"^M3 微结构已启用定向纤维取向张量 \((.+?)\)", s)
            m_sc = re.match(r"^已启用 M4 子步守恒模式 \((.+?)\)", s)
            m_lam = re.match(r"^当前初始孔隙率 ([0-9.]+)% 高于 45%，超出 m8-laminate-crack", s)
            m_buoy = re.match(r"^已启用 M10 热浮力对流模式 \((.+?)\)", s)
            m_awp = re.match(r"^已启用 M10 显式入口预热 / 轴向炉壁温场剖面 \((.+?)，入口气温度 ([0-9.]+) °C\)", s)
            m_oc = re.match(r"^已启用 M10 闭孔后外表面结壳覆层追踪 \((.+?)\)", s)
            if m_fo:
                en_issues.append(_format_window_issue_en("WINDOW_M3_FIBER_ORIENTATION", {"orientation": m_fo.group(1)}, s))
            elif m_sc:
                en_issues.append(_format_window_issue_en("WINDOW_M4_SUBSTEP_CONSERVATION", {"mode": m_sc.group(1)}, s))
            elif m_lam:
                en_issues.append(
                    _format_window_issue_en(
                        "WINDOW_M8_LAMINATE_HIGH_POROSITY_OOW",
                        {"initialPorosityPct": float(m_lam.group(1))},
                        s,
                    )
                )
            elif m_buoy:
                en_issues.append(_format_window_issue_en("WINDOW_M10_BUOYANCY", {"mode": m_buoy.group(1)}, s))
            elif m_awp:
                en_issues.append(
                    _format_window_issue_en(
                        "WINDOW_M10_AXIAL_WALL_PROFILE",
                        {"mode": m_awp.group(1), "inletGasTempC": float(m_awp.group(2))},
                        s,
                    )
                )
            elif m_oc:
                en_issues.append(_format_window_issue_en("WINDOW_M10_OVERCOAT_CRUST", {"model": m_oc.group(1)}, s))
            else:
                en_issues.append(localize_error_message(s, "en"))
        out["windowIssues"] = en_issues
    if out.get("literatureConfidence") == "trend-only" or out.get("windowIssues"):
        stmt += " Operating conditions lie outside the built-in literature coverage window; extrapolation is for trend analysis only."
    out["accuracyStatement"] = stmt

    checks = out.get("literatureChecks")
    if isinstance(checks, list) and checks:
        new_checks = []
        for chk in checks:
            if isinstance(chk, Mapping):
                c_copy = dict(chk)
                if c_copy.get("caveat"):
                    c_copy["caveat"] = (
                        "Broad endpoint envelope rather than a strict reproduction; "
                        "original furnace geometry, flow rate, and full mass-gain curve are not fully specified."
                    )
                new_checks.append(c_copy)
            else:
                new_checks.append(chk)
        out["literatureChecks"] = new_checks

    if out.get("requiredForPaperReproduction"):
        out["requiredForPaperReproduction"] = list(_REQUIRED_FOR_PAPER_EN)
    return out


def _localize_contextual_paper_en(paper: Mapping[str, Any]) -> dict[str, Any]:
    pid = str(paper.get("id") or "")
    spec = _CONTEXTUAL_PAPERS_EN.get(pid)
    if not spec:
        return dict(paper)
    out = dict(paper)
    for k in ("paper", "sourceLocation", "use"):
        if k in spec:
            out[k] = spec[k]
    if "conditionsPatch" in spec and isinstance(out.get("conditions"), Mapping):
        out["conditions"] = {**out["conditions"], **spec["conditionsPatch"]}
    if "wallProfileMap" in spec and isinstance(out.get("observations"), list):
        wmap = spec["wallProfileMap"]
        out["observations"] = [
            {**obs, "wallProfile": wmap.get(obs.get("wallProfile"), obs.get("wallProfile"))}
            if isinstance(obs, Mapping) and "wallProfile" in obs
            else obs
            for obs in out["observations"]
        ]
    return out


def _localize_intake_audit_en(audit: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(audit)
    if isinstance(out.get("errors"), list):
        out["errors"] = [localize_error_message(str(e), "en") for e in out["errors"]]
    if isinstance(out.get("warnings"), list):
        out["warnings"] = [localize_error_message(str(w), "en") for w in out["warnings"]]
    return out


def _localize_blind_zh(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Localize English-only blind-catalog / blind-run UI prose for zh-CN (Copy-on-Write)."""
    out = dict(payload)
    if isinstance(out.get("note"), str) and "Read-only independent" in out["note"]:
        out["note"] = _BLIND_NOTE_ZH
    if isinstance(out.get("frozenModelPresets"), list):
        new_presets = []
        for p in out["frozenModelPresets"]:
            if isinstance(p, Mapping) and p.get("id") in _BLIND_PRESET_LABELS_ZH:
                new_presets.append({**p, "label": _BLIND_PRESET_LABELS_ZH[str(p["id"])]})
            else:
                new_presets.append(p)
        out["frozenModelPresets"] = new_presets
    if isinstance(out.get("gapLedger"), Mapping):
        gl = dict(out["gapLedger"])
        if isinstance(gl.get("targets"), list):
            gl["targets"] = [
                {**t, "detail": _BLIND_GAP_DETAIL_ZH.get(str(t.get("id")), t.get("detail"))}
                if isinstance(t, Mapping)
                else t
                for t in gl["targets"]
            ]
        out["gapLedger"] = gl

    def _loc_preset_rows(rows: list[Any]) -> list[Any]:
        res_rows = []
        for r in rows:
            if isinstance(r, Mapping) and r.get("skipped") and r.get("skipCode") == "PRESET_METHANE_ONLY":
                pid = str(r.get("modelPreset", ""))
                km = str(r.get("kineticsModel", ""))
                if pid.startswith("m10-"):
                    prefix = "M10 甲烷外表面结壳预设"
                elif km == "m9-methane-creck-pah":
                    prefix = "M9 甲烷双层多环芳烃 CRECK 预设"
                elif pid.startswith("m8-laminate-"):
                    prefix = "M8 层合板裂纹甲烷预设"
                elif km == "m7-high-t-pah-soot":
                    prefix = "M7 高温多环芳烃烟炱预设"
                elif pid.startswith("m7-"):
                    prefix = "M7 双尺度甲烷预设"
                elif km.startswith("m6-"):
                    prefix = "M6 甲烷动力学预设"
                else:
                    prefix = "M3 动力学预设"
                res_rows.append({
                    **r,
                    "skipReason": f"{prefix}「{pid}」({km}) 仅支持甲烷 (CH4)，已在丙烷数据集上自动跳过。",
                })
            elif isinstance(r, Mapping) and r.get("skipped") and r.get("skipCode") == "PRESET_PROPANE_ONLY":
                pid = str(r.get("modelPreset", ""))
                km = str(r.get("kineticsModel", ""))
                if pid.startswith("m10-"):
                    prefix = "M10 丙烷外表面结壳预设"
                elif km == "m9-propane-2tier-pah":
                    prefix = "M9 丙烷双层多环芳烃预设"
                elif km == "m8-propane-pah":
                    prefix = "M8 丙烷重芳烃烟炱预设"
                elif pid.startswith("m7-"):
                    prefix = "M7 双尺度丙烷预设"
                else:
                    prefix = "M6 丙烷动力学预设"
                res_rows.append({
                    **r,
                    "skipReason": f"{prefix}「{pid}」({km}) 仅支持丙烷 (C3H8)，已在甲烷数据集上自动跳过。",
                })
            elif isinstance(r, Mapping) and r.get("overcoatModel") == "external-crust" and isinstance(r.get("displayCases"), list):
                loc_cases = []
                for dc in r["displayCases"]:
                    if isinstance(dc, Mapping) and isinstance(dc.get("predicted"), str):
                        pred = (
                            dc["predicted"]
                            .replace(" · comb ", " · 合并外速 ")
                            .replace(", oc ", "，外结壳 ")
                            .replace(" · oc ", " · 外结壳 ")
                            .replace(" · B/T ", " · 底/顶结壳 ")
                        )
                        loc_cases.append({**dc, "predicted": pred} if pred != dc["predicted"] else dc)
                    else:
                        loc_cases.append(dc)
                res_rows.append({**r, "displayCases": loc_cases})
            else:
                res_rows.append(r)
        return res_rows

    if isinstance(out.get("datasets"), list) and "results" in out and isinstance(out["results"], Mapping):
        new_ds_list = []
        new_res_map: dict[str, Any] = {}
        for ds in out["datasets"]:
            if isinstance(ds, Mapping) and isinstance(ds.get("results"), list):
                loc_rows = _loc_preset_rows(ds["results"])
                ds_copy = {**ds, "results": loc_rows, "presets": loc_rows}
                new_ds_list.append(ds_copy)
                if "sourceId" in ds_copy:
                    new_res_map[str(ds_copy["sourceId"])] = ds_copy
            else:
                new_ds_list.append(ds)
        out["datasets"] = new_ds_list
        out["results"] = new_res_map
    return out


def localize_response_payload(payload: Any, locale: Locale) -> Any:
    """Pure Copy-on-Write post-cache response localizer.

    Never mutates input dicts/lists in place; never deep-copies voxel/slice base64 arrays.
    """
    if not isinstance(payload, Mapping):
        return payload

    # --- zh-CN path: fast-path O(1) for canonical Chinese payloads; localize only EN-only fields ---
    if locale == "zh-CN":
        if payload.get("split") == "blind":
            return _localize_blind_zh(payload)
        if "modelMeaning" in payload and isinstance(payload["modelMeaning"], Mapping):
            out = dict(payload)
            out["modelMeaning"] = dict(_MODEL_MEANING_ZH)
            return out
        return payload

    # --- en path: Copy-on-Write structural sharing ONLY on metadata sub-trees ---
    out = dict(payload)

    # 1. Health & OpenFOAM status
    if isinstance(out.get("openfoam"), Mapping):
        out["openfoam"] = _localize_openfoam_dict_en(out["openfoam"])
    if out.get("mode") in ("remote", "native", "docker", "unavailable") and "available" in out and "message" in out:
        out = _localize_openfoam_dict_en(out)

    # 2. Simulation payload (top-level or nested)
    if isinstance(out.get("solverWarnings"), list) and out["solverWarnings"]:
        sw = out["solverWarnings"]
        sw_entries = out.get("solverWarningEntries")
        if isinstance(sw_entries, list) and len(sw_entries) == len(sw):
            out["solverWarnings"] = [
                _format_solver_warning_en(str(e.get("code", "")), e.get("params") or {}, str(w))
                for e, w in zip(sw_entries, sw)
            ]
        else:
            out["solverWarnings"] = [_format_solver_warning_en("", {}, str(w)) for w in sw]

    if isinstance(out.get("sootRisk"), Mapping):
        out["sootRisk"] = _localize_soot_risk_en(out["sootRisk"])

    if isinstance(out.get("validation"), Mapping):
        out["validation"] = _localize_validation_en(out["validation"])

    if isinstance(out.get("diagnostics"), Mapping):
        diag = out["diagnostics"]
        if isinstance(diag.get("boundaryAudit"), Mapping):
            out["diagnostics"] = {**diag, "boundaryAudit": _localize_boundary_audit_en(diag["boundaryAudit"])}

    # 3. Literature benchmarks catalog & validation run
    if isinstance(out.get("note"), str) and "文献包络" in out["note"]:
        out["note"] = _BENCHMARKS_NOTE_EN

    if isinstance(out.get("benchmarks"), list):
        new_b = []
        for item in out["benchmarks"]:
            if isinstance(item, Mapping) and item.get("id") in _LITERATURE_ENVELOPES_EN:
                spec = _LITERATURE_ENVELOPES_EN[str(item["id"])]
                new_b.append({**item, **spec})
            else:
                new_b.append(item)
        out["benchmarks"] = new_b

    if isinstance(out.get("quantitativeCases"), list):
        new_q = []
        for item in out["quantitativeCases"]:
            if isinstance(item, Mapping):
                q_copy = dict(item)
                qid = str(q_copy.get("id") or "")
                if qid in _QUANTITATIVE_GAPS_EN:
                    q_copy["knownGap"] = _QUANTITATIVE_GAPS_EN[qid]
                pred = q_copy.get("prediction")
                if isinstance(pred, Mapping) and isinstance(pred.get("boundaryAudit"), Mapping):
                    q_copy["prediction"] = {
                        **pred,
                        "boundaryAudit": _localize_boundary_audit_en(pred["boundaryAudit"]),
                    }
                new_q.append(q_copy)
            else:
                new_q.append(item)
        out["quantitativeCases"] = new_q

    if isinstance(out.get("li2008Source"), Mapping):
        out["li2008Source"] = {**out["li2008Source"], "knownGap": _LI2008_KNOWN_GAP_EN}

    if isinstance(out.get("li2008Transfer"), Mapping):
        li = dict(out["li2008Transfer"])
        if isinstance(li.get("source"), Mapping):
            li["source"] = {**li["source"], "knownGap": _LI2008_KNOWN_GAP_EN}
        if isinstance(li.get("cases"), list):
            li["cases"] = [
                {**c, "boundaryAudit": _localize_boundary_audit_en(c["boundaryAudit"])}
                if isinstance(c, Mapping) and isinstance(c.get("boundaryAudit"), Mapping)
                else c
                for c in li["cases"]
            ]
        out["li2008Transfer"] = li

    if isinstance(out.get("contextualPapers"), list):
        out["contextualPapers"] = [
            _localize_contextual_paper_en(p) if isinstance(p, Mapping) else p
            for p in out["contextualPapers"]
        ]

    if isinstance(out.get("flowSensitivity"), Mapping):
        fs = dict(out["flowSensitivity"])
        if fs.get("assumption"):
            fs["assumption"] = _FLOW_SENSITIVITY_ASSUMPTION_EN
        out["flowSensitivity"] = fs

    if "interpretation" in out and isinstance(out.get("interpretation"), str):
        out["interpretation"] = _localize_interpretation_en(out)

    # 4. Calibration & Multi-Calibration
    if isinstance(out.get("warnings"), list) and "calibratedConfig" in out:
        en_w = []
        for w in out["warnings"]:
            s = str(w)
            if s in _CALIBRATION_WARNINGS_EN:
                en_w.append(_CALIBRATION_WARNINGS_EN[s])
            else:
                m_sur = _CALIBRATION_SURROGATE_RE.match(s)
                if m_sur:
                    en_w.append(
                        f"Fast grid could not resolve the current felt geometry; inversion automatically upgraded to the "
                        f"{m_sur.group(1)} grid. An independent forward grid-convergence check is still recommended."
                    )
                else:
                    en_w.append(localize_error_message(s, "en"))
        out["warnings"] = en_w

    if isinstance(out.get("intakeAudit"), Mapping):
        out["intakeAudit"] = _localize_intake_audit_en(out["intakeAudit"])

    # 5. Digital Twin replay & archived runs
    if isinstance(out.get("rows"), list) and ("plcSummary" in out or "simulation" in out):
        new_rows = []
        for row in out["rows"]:
            if isinstance(row, Mapping) and isinstance(row.get("label"), str):
                m_layer = re.match(r"^碳毡第 (\d+) 层$", row["label"])
                if m_layer:
                    new_rows.append({**row, "label": f"Felt Layer {m_layer.group(1)}"})
                    continue
            new_rows.append(row)
        out["rows"] = new_rows

    if isinstance(out.get("simulation"), Mapping):
        out["simulation"] = localize_response_payload(out["simulation"], locale)

    if isinstance(out.get("runs"), list):
        new_runs = []
        for r in out["runs"]:
            if isinstance(r, Mapping) and isinstance(r.get("name"), str):
                name = r["name"]
                if name == "工业炉次复盘":
                    new_runs.append({**r, "name": "Industrial Furnace Replay"})
                else:
                    m_rn = re.match(r"^炉次-(.+)$", name)
                    new_runs.append({**r, "name": f"Run-{m_rn.group(1)}"} if m_rn else r)
            else:
                new_runs.append(r)
        out["runs"] = new_runs

    # 6. Background Jobs (list & single job snapshot)
    if isinstance(out.get("jobs"), list):
        out["jobs"] = [localize_response_payload(j, locale) if isinstance(j, Mapping) else j for j in out["jobs"]]
    if "state" in out and "id" in out:
        if isinstance(out.get("title"), str) and out["title"]:
            out["title"] = _localize_job_title_en(out["title"])
        if isinstance(out.get("error"), str) and out["error"]:
            out["error"] = localize_error_message(out["error"], "en")
        if isinstance(out.get("progress"), Mapping):
            prog = out["progress"]
            if isinstance(prog.get("phase"), str) and prog["phase"] in _EXACT_ERRORS_EN:
                out["progress"] = {**prog, "phase": _EXACT_ERRORS_EN[prog["phase"]]}
        if isinstance(out.get("result"), Mapping):
            out["result"] = localize_response_payload(out["result"], locale)

    # 7. OpenFOAM SSE progress phase
    if isinstance(out.get("phase"), str) and out["phase"] in _EXACT_ERRORS_EN:
        out["phase"] = _EXACT_ERRORS_EN[out["phase"]]

    return out
