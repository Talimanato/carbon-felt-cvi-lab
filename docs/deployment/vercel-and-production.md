# Vercel 与生产级部署指南（Google 登录 + Neon Postgres + Vercel Blob + Vercel Queues）

## 1. 生产架构总览

本仓库通过标准 GA [vercel.json](../../vercel.json) 与 [pyproject.toml](../../pyproject.toml) 将以下能力组合在同一个 Vercel 项目中：

| 组件 | 作用 | 说明 |
|---|---|---|
| **Vite 前端 (`dist/`)** | 静态托管与全球 CDN | 浅色主题工作台、Google 登录入口、「我的任务」弹窗 |
| **FastAPI API (`api/index.py`)** | OAuth 2.0 登录、任务入队与查询 | 默认 300 s（Pro/Enterprise 可至 800 s），流式返回大结果绕过 4.5 MB 限制 |
| **Vercel Queues Worker (`api/queue_worker.py`)** | 真正的云端后台异步计算 | 通过 `queue/v2beta` 订阅 `cvi-jobs` 主题，关掉浏览器后仍在后台跑完并支持重试 |
| **Neon Postgres (`DATABASE_URL`)** | 持久化用户表、任务状态与进度 | Vercel Marketplace 一键开通，自动注入 `DATABASE_URL` / `POSTGRES_URL` |
| **Vercel Blob (`BLOB_READ_WRITE_TOKEN`)** | 持久化 gzip 压缩后的完整仿真结果与三维场 | 自动适配 `private` / `public` Store，避免 `/tmp` 冷启动丢失 |
| **OpenFOAM + Cantera（可选外部节点）** | 百万网格 MPI 求解 | 通过 `CVI_OPENFOAM_WORKER_URL` 指向独立 Linux/ECS/K8s 容器 |

---

## 2. 开通与配置步骤（Vercel Dashboard 操作清单）

### 第 1 步：在 Vercel 控制台开通 Neon Postgres 与 Vercel Blob
1. 打开 Vercel 项目 → **Storage** → **Create Database**：
   - 添加 **Neon Postgres**（Marketplace 集成），关联到当前项目（Production & Preview），Vercel 会自动注入 `DATABASE_URL` / `POSTGRES_URL`。
   - 添加 **Vercel Blob** Store（建议选 **Private**），关联到当前项目，Vercel 会自动注入 `BLOB_READ_WRITE_TOKEN`。
2. 首次请求到来时，后端会自动执行 `CREATE TABLE IF NOT EXISTS` 创建 `users`、`jobs`、`audit_logs` 表，无需手动跑迁移。

### 第 2 步：在 Google Cloud Console 创建 OAuth 2.0 凭据
1. 进入 [Google Cloud Console → APIs & Services → Credentials](https://console.cloud.google.com/apis/credentials) → **Create Credentials → OAuth client ID**（类型选 **Web application**）。
2. 在 **Authorized redirect URIs** 中添加你的线上域名回调地址：
   ```text
   https://<你的Vercel域名>/api/auth/google/callback
   ```
   （如本地调试可额外添加 `http://localhost:8000/api/auth/google/callback`。）
3. 记下生成的 `Client ID` 和 `Client Secret`。

### 第 3 步：在 Vercel 项目配置环境变量
在 Vercel Dashboard → **Settings → Environment Variables** 中添加：

```bash
# 必填：Google OAuth 2.0（配置后自动开启计算接口登录保护）
GOOGLE_CLIENT_ID=你的-google-client-id.apps.googleusercontent.com
GOOGLE_CLIENT_SECRET=你的-google-client-secret

# 强烈建议：32字节以上随机密钥，用于签名 HttpOnly Session Cookie
# 可在终端用 `openssl rand -hex 32` 生成
AUTH_SESSION_SECRET=你的随机64位十六进制密钥

# 推荐：强制所有重算接口登录后使用（默认在配置 GOOGLE_CLIENT_ID 后自动为 true）
CVI_REQUIRE_AUTH=true

# 可选：单用户最大并发后台任务数（默认 2）
CVI_USER_MAX_CONCURRENT_JOBS=2

# 可选：管理员 Google 邮箱（逗号分隔，可查看全部任务与审计日志）
CVI_ADMIN_EMAILS=your-email@gmail.com

# 可选：若 Vercel 绑定了自定义域名，显式固定对外基准 URL
# PUBLIC_BASE_URL=https://cvi.yourdomain.com

# 可选：连接独立 OpenFOAM 生产计算节点
# CVI_OPENFOAM_WORKER_URL=https://openfoam-worker.example.com
```

配置完成后在 Vercel 触发一次 **Redeploy**，打开首页右上角即可看到 **Google 登录**，在「求解 → 任务执行」中自动出现 **云端后台作业 (关页续算)**。

---

## 3. 防恶意操作与 DDoS（Vercel Firewall 推荐规则）

Vercel 所有套餐已自带免费 L3/L4/L7 自动 DDoS 缓解（被拦截流量不计费）。建议再叠加以下 WAF 限流与 Bot 防护规则（先用 `log` 观察，确认无误伤后改为 `rate_limit` / `challenge`）：

```bash
# 1) 重算写接口按 IP 限流（每分钟最多 20 次）
vercel firewall rules add "Rate limit CVI compute POST" \
  --condition '{"type":"path","op":"pre","value":"/api/"}' \
  --condition '{"type":"method","op":"eq","value":"POST"}' \
  --action rate_limit \
  --rate-limit-window 60 \
  --rate-limit-requests 20 \
  --rate-limit-keys ip \
  --rate-limit-action log --yes

# 2) 只读查询接口按 IP 限流（每分钟最多 120 次）
vercel firewall rules add "Rate limit CVI API GET" \
  --condition '{"type":"path","op":"pre","value":"/api/"}' \
  --condition '{"type":"method","op":"eq","value":"GET"}' \
  --action rate_limit \
  --rate-limit-window 60 \
  --rate-limit-requests 120 \
  --rate-limit-keys ip \
  --rate-limit-action log --yes

# 3) 开启 Bot Protection（先 log 再切 challenge）
vercel firewall managed-rulesets update bot-protection --action log --yes

# 4) 核对差异并发布
vercel firewall diff
vercel firewall publish
```

同时建议在 Vercel Dashboard → **Settings → Billing → Spend Management** 设置月度预算上限与超额自动暂停，彻底兜底防刷账单。
