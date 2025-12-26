# Triton Model Reasoning Service

基于 NVIDIA Triton Inference Server 的高性能图像推理服务，集成 DALI GPU 加速预处理和 YOLOv11 目标检测。

**同时提供 CPU 容灾版本**，API 接口完全兼容，可在无 GPU 环境下部署。

## 架构概述

### GPU 版本 (生产环境)

```
┌─────────────────┐     ┌─────────────────────────────────────────────┐
│   API Service   │────▶│           Triton Inference Server           │
│   (FastAPI)     │     │  ┌─────────┐  ┌─────────┐  ┌──────────┐     │
│   Port: 8080    │     │  │  DALI   │─▶│  YOLO   │─▶│ PostProc │     │
└─────────────────┘     │  │ Preproc │  │  Model  │  │  Python  │     │
                        │  └─────────┘  └─────────┘  └──────────┘     │
                        │         ensemble_model Pipeline             │
                        └─────────────────────────────────────────────┘
```

### CPU 版本 (容灾备用)

```
┌─────────────────────────────────────────┐
│         CPU Inference Service           │
│  ┌─────────┐  ┌─────────┐  ┌────────┐   │
│  │ Pillow  │─▶│  ONNX   │─▶│ NumPy  │   │
│  │ Preproc │  │ Runtime │  │Postproc│   │
│  └─────────┘  └─────────┘  └────────┘   │
│           单容器, 无 GPU 依赖           │
└─────────────────────────────────────────┘
```

## 环境要求

### GPU 版本
- Docker & Docker Compose
- NVIDIA GPU & NVIDIA Container Toolkit
- 至少 4GB GPU 显存

### CPU 版本 (容灾)
- Docker & Docker Compose
- 无需 GPU

## 快速开始

### 1. 生成 API 密钥

```bash
./setup_api_key.sh
```

### 2. 添加模型文件

将 ONNX 模型放置到模型目录：

```bash
cp your_model.onnx model_repository/dect_model/1/model.onnx
```

### 3. 启动服务

```bash
docker compose up -d
```

### 4. 验证服务

```bash
# 健康检查
curl http://localhost:8080/health

# 运行测试
uv run test_system.py
```

## API 接口

### 认证

所有需要认证的接口需在请求头添加：
```
X-API-Key: <your_api_key>
```

### 1. 图像推理

**POST** `/predict`

```bash
# Base64 图片
curl -X POST http://localhost:8080/predict \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64_encoded_image>"}'

# URL 图片
curl -X POST http://localhost:8080/predict \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/image.jpg"}'
```

**响应**：
```json
{
  "result": 1,
  "model": "ensemble_model",
  "version": "1",
  "latency_ms": 45.23
}
```

- `result`: 1 = 检测到目标, 0 = 未检测到

### 2. 健康检查

**GET** `/health` (无需认证)

```bash
curl http://localhost:8080/health
```

### 3. 版本查询

**GET** `/version` (无需认证)

```bash
curl http://localhost:8080/version
```

**响应**：
```json
{
  "api_version": "1.0.0",
  "model_version": "1.0.0",
  "model_info": {
    "version": "1.0.0",
    "release_date": "2025-12-08",
    "description": "Initial release"
  },
  "mode": "gpu"
}
```

### 4. 模型管理

```bash
# 获取模型列表
curl -H "X-API-Key: $API_KEY" http://localhost:8080/models

# 获取模型详情
curl -H "X-API-Key: $API_KEY" http://localhost:8080/models/ensemble_model

# 加载模型
curl -X POST -H "X-API-Key: $API_KEY" http://localhost:8080/models/ensemble_model/load

# 卸载模型
curl -X POST -H "X-API-Key: $API_KEY" http://localhost:8080/models/ensemble_model/unload
```

### 4. 缓存管理

```bash
# 查看缓存统计
curl -H "X-API-Key: $API_KEY" http://localhost:8080/cache/stats

# 清理缓存
curl -X POST -H "X-API-Key: $API_KEY" http://localhost:8080/cache/clear
```

## 测试工具

```bash
# 常规接口测试
uv run test_system.py

# 压力测试 (寻找延迟阈值)
uv run test_system.py --stress

# 稳定性测试 (持续监测)
uv run test_system.py --stability --concurrency 4 --duration 60

# 全部测试
uv run test_system.py --all
```

## 目录结构

```
model-reasoning-service/
├── docker-compose.yml      # GPU 版 Docker 编排
├── docker-compose.cpu.yml  # CPU 版 Docker 编排
├── Dockerfile.api          # GPU API 服务镜像
├── Dockerfile.cpu          # CPU 版服务镜像
├── Dockerfile.triton       # Triton 服务镜像
├── main.py                 # GPU API 服务代码
├── main_cpu.py             # CPU API 服务代码
├── cpu_inference.py        # CPU 推理模块
├── setup_api_key.sh        # API 密钥生成脚本
├── test_system.py          # 测试脚本
├── pack.sh                 # 打包脚本
├── scripts/
│   └── deploy-cpu.sh       # CPU 一键部署脚本
├── model_repository/       # Triton 模型仓库
│   ├── dali_preproc/       # DALI 预处理模型
│   │   ├── config.pbtxt
│   │   └── 1/dali.py
│   ├── dect_model/         # 检测模型 (ONNX/TensorRT)
│   │   ├── config.pbtxt
│   │   └── 1/model.onnx    # 需手动添加
│   ├── postproc/           # 后处理模型
│   │   ├── config.pbtxt
│   │   └── 1/model.py
│   └── ensemble_model/     # 流水线编排
│       └── config.pbtxt
└── data/
    └── test_image.jpg      # 测试图片
```

## 模型要求

检测模型输入输出规范：

| 项目 | 规格 |
|------|------|
| 输入名称 | `images` |
| 输入形状 | `[batch, 3, 640, 640]` |
| 输入类型 | FP32 |
| 输出名称 | `output0` |
| 输出形状 | `[batch, num_classes+4, num_detections]` |
| 输出类型 | FP32 |

支持的模型格式：
- ONNX (`.onnx`)
- TensorRT (`.plan`)

## 打包部署

```bash
# 打包 GPU 和 CPU 两个版本
./scripts/pack.sh

# 仅打包 GPU 版本
./scripts/pack.sh --gpu

# 仅打包 CPU 版本
./scripts/pack.sh --cpu

# 自定义包名
./scripts/pack.sh --name my-service
```

输出位置: `releases/` 目录

| 版本 | 内容 |
|------|------|
| GPU | Triton + DALI + 完整模型仓库配置 |
| CPU | 单容器 + ONNX Runtime + 部署脚本 |

> **注意**: 模型文件 (.onnx/.plan) 不包含在部署包中，需使用模型发布包单独安装

## CPU 容灾部署

用于无 GPU 环境的备用部署，API 接口与 GPU 版本完全兼容。

### 一键部署

```bash
# 使用默认模型路径
./scripts/deploy-cpu.sh

# 指定模型文件和端口
./scripts/deploy-cpu.sh /path/to/model.onnx 8080
```

### 手动部署

```bash
# 1. 确保模型文件就位
cp your_model.onnx model_repository/dect_model/1/model.onnx

# 2. 生成 API 密钥 (如果没有)
./setup_api_key.sh

# 3. 启动服务
# 在线环境 (自动构建):
docker compose -f docker-compose.cpu.yml up -d
# 离线环境 (已加载镜像):
# docker compose -f docker-compose.cpu.yml up -d --no-build

# 4. 验证服务
curl http://localhost:8080/health
```

### CPU vs GPU 版本对比

| 特性 | GPU 版本 | CPU 版本 |
|------|----------|----------|
| 容器数量 | 2 (API + Triton) | 1 (单容器) |
| 硬件要求 | NVIDIA GPU | 无特殊要求 |
| 延迟 | ~50ms | ~400ms |
| 适用场景 | 生产环境 | 容灾备用 |
| API 兼容性 | 基准 | 完全兼容 |

### CPU 版本文件

```
├── main_cpu.py             # CPU 版 API 服务
├── cpu_inference.py        # ONNX Runtime 推理模块
├── Dockerfile.cpu          # CPU 容器定义
├── docker-compose.cpu.yml  # CPU 部署配置
└── scripts/
    └── deploy-cpu.sh       # 一键部署脚本
```

## 模型发布流程

### AI 工程师 - 创建发布包

```bash
# 打包模型为自解压发布包
./scripts/pack-model.sh ./best.onnx 1.2.0 "新增检测类别"

# 输出: releases/model-v1.2.0-release.run
```

发布包为自包含文件，包含：
- 模型文件 (model.onnx)
- 版本元数据 (model_version.json)
- 安装和回滚脚本

---

## 运维工程师部署指南

### 收到的文件

运维工程师收到 3 类文件：

| 文件 | 用途 |
|------|------|
| `model-reasoning-service-*_v*.tar.gz` | 部署包 (代码+配置+脚本) |
| `*-images_v*.tar.gz` | Docker 镜像 (离线部署) |
| `model-v*.run` | 模型发布包 (自解压) |

> 加载脚本 (`load-*-images.sh`) 已包含在部署包的 `scripts/` 目录中

### GPU 版本部署 (生产环境)

**要求**: NVIDIA GPU + Docker + NVIDIA Container Toolkit

```bash
# 1. 解压部署包
tar -xzf model-reasoning-service-gpu_v1.0.0_*.tar.gz
cd model-reasoning-service

# 2. 加载镜像 (离线环境)
./scripts/load-gpu-images.sh ../gpu-images_v1.0.0_*.tar.gz

# 3. 安装模型
./model-v1.0.0-release.run

# 4. 配置 (可选)
./scripts/setup_api_key.sh  # 或手动编辑 .env

# 5. 启动服务
# 离线环境 (已加载镜像): 使用 --no-build 跳过构建
docker compose up -d --no-build
# 在线环境: 正常启动
# docker compose up -d

# 6. 验证
curl http://localhost:8080/health
curl http://localhost:8080/version
```

### CPU 版本部署 (容灾环境)

**要求**: Docker (无需 GPU)

```bash
# 1. 解压部署包
tar -xzf model-reasoning-service-cpu_v1.0.0_*.tar.gz
cd model-reasoning-service-cpu

# 2. 加载镜像 (离线环境)
./scripts/load-cpu-images.sh ../cpu-images_v1.0.0_*.tar.gz

# 3. 安装模型
./model-v1.0.0-release.run

# 4. 配置 (可选)
./scripts/setup_api_key.sh  # 或手动编辑 .env

# 5. 启动服务
# 离线环境 (已加载镜像): 使用 --no-build 跳过构建
docker compose -f docker-compose.cpu.yml up -d --no-build
# 在线环境: 正常启动
# docker compose -f docker-compose.cpu.yml up -d

# 6. 验证
curl http://localhost:8080/health
curl http://localhost:8080/version
```

### 端口配置

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `API_PORT` | 8080 | API 服务端口 (GPU/CPU 通用) |
| `TRITON_HTTP_PORT` | 8000 | Triton HTTP 端口 (仅 GPU) |
| `TRITON_GRPC_PORT` | 8001 | Triton gRPC 端口 (仅 GPU) |
| `TRITON_METRICS_PORT` | 8002 | Triton 监控端口 (仅 GPU) |

**修改端口示例**:
```bash
# 修改 .env 文件
echo "API_PORT=9000" >> .env

# 重启服务
docker compose down && docker compose up -d
```

### 更新模型

```bash
# 1. 进入项目目录
cd /path/to/model-reasoning-service

# 2. 执行新版本发布包
chmod +x model-v1.2.0-release.run
./model-v1.2.0-release.run

# 3. 重启服务
docker compose restart        # GPU 版本
docker compose -f docker-compose.cpu.yml restart  # CPU 版本

# 4. 验证版本
curl http://localhost:8080/version
```

### 回滚模型

```bash
./model-v1.2.0-release.run --rollback
docker compose restart
```

## 性能参考

在 A100 GPU 上测试结果：

| 并发数 | QPS | 平均延迟 | P95 延迟 |
|--------|-----|----------|----------|
| 4 | ~50 | ~70ms | ~100ms |
| 8 | ~60 | ~115ms | ~140ms |
| 16 | ~65 | ~215ms | ~235ms |
| 32 | ~65 | ~430ms | ~480ms |

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| API_KEY | - | API 访问密钥 |
| API_PORT | 8080 | API 服务端口 |
| TRITON_HTTP_PORT | 8000 | Triton HTTP 端口 |
| TRITON_GRPC_PORT | 8001 | Triton gRPC 端口 |
| TRITON_METRICS_PORT | 8002 | Triton 指标端口 |

## 故障排查

```bash
# 查看服务日志
docker compose logs -f api-service
docker compose logs -f triton-server

# 检查 Triton 模型状态
curl http://localhost:8000/v2/models

# 重启服务
docker compose restart
```

## License

MIT
