# Vercel 与生产级部署指南

## 1. 在 Vercel 上部署后端的能力与边界

本仓库已提供标准 GA [vercel.json](../../vercel.json)（Vite 静态前端 + Python ASGI Serverless Function `api/index.py` 统一部署）与 [pyproject.toml](../../pyproject.toml) 精简依赖声明：

| 功能模块 | 在 Vercel 上的运行状态 | 说明与建议 |
|---|---|---|
| **Vite 前端 + 离线 WebWorker** | 直接可用 | 静态托管，全球 CDN 分发 |
| **FastAPI + Python FVM（2D-RZ / 3D）** | 直接可用 | 由根 `pyproject.toml`（与 `backend/requirements-vercel.txt` 保持一致，< 500 MB）自动安装依赖；若需完整 `cantera` 自定义 YAML，可改用 [docker/Dockerfile.vercel-container](../../docker/Dockerfile.vercel-container) 或开启 `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` |
| **P0 / P2 物理、力学、Pareto 优化、PLC 解析** | 直接可用 | 默认函数时长 300 s（Pro/Enterprise 可至 800 s），常规求解与优化可顺利完成 |
| **后台作业 `/api/jobs`、炉次库、场产物** | 临时可用（`/tmp` 易失） | Vercel 函数文件系统除 `/tmp` 外只读；已自动在 `VERCEL=1` 时将本地路径指向 `/tmp`，生产持久化建议配置 `BLOB_READ_WRITE_TOKEN`（Vercel Blob）及外部 Postgres |
| **OpenFOAM + Cantera 百万网格 MPI** | **需外部计算节点** | Vercel 函数不支持 Docker-in-Docker 或多节点 MPI；通过配置环境变量 `CVI_OPENFOAM_WORKER_URL` 指向独立的 Linux/ECS/K8s `openfoam-worker` 容器即可无缝联动，同时 Vercel 端仍可直接导出 `.tar.gz` OpenFOAM 算例包 |

## 2. 推荐环境变量

```bash
# 可选：大体积场文件持久化到 Vercel Blob（突破 4.5 MB 响应上限与 /tmp 易失）
BLOB_READ_WRITE_TOKEN=...

# 可选：连接独立 OpenFOAM 生产计算节点
CVI_OPENFOAM_WORKER_URL=https://openfoam-worker.example.com

# 可选：开启 P3 RBAC 认证与审计
CVI_AUTH_ENABLED=true
CVI_API_TOKENS=admin:your-admin-token,engineer:your-eng-token,viewer:your-view-token
```
