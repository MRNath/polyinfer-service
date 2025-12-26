#!/bin/bash
#
# 部署包打包脚本
# 为 GPU 和 CPU 版本创建完整的部署发行包
#
# 使用方法:
#   ./scripts/pack.sh              # 打包 GPU 和 CPU 两个版本
#   ./scripts/pack.sh --gpu        # 仅打包 GPU 版本
#   ./scripts/pack.sh --cpu        # 仅打包 CPU 版本
#   ./scripts/pack.sh --name NAME  # 自定义包名
#

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# 读取版本
API_VERSION=$(cat VERSION 2>/dev/null || echo "unknown")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# 默认参数
PACK_GPU=false
PACK_CPU=false
CUSTOM_NAME=""

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)
            PACK_GPU=true
            shift
            ;;
        --cpu)
            PACK_CPU=true
            shift
            ;;
        --name)
            CUSTOM_NAME="$2"
            shift 2
            ;;
        *)
            CUSTOM_NAME="$1"
            shift
            ;;
    esac
done

# 如果没指定，则两者都打包
if [ "$PACK_GPU" = false ] && [ "$PACK_CPU" = false ]; then
    PACK_GPU=true
    PACK_CPU=true
fi

# 输出目录
OUTPUT_DIR="$PROJECT_DIR/releases"
mkdir -p "$OUTPUT_DIR"

echo ""
echo "=========================================="
echo -e "${BLUE}  部署包打包工具 v${API_VERSION}${NC}"
echo "=========================================="
echo ""

# 打包 GPU 版本
pack_gpu() {
    local PACK_NAME="${CUSTOM_NAME:-model-reasoning-service-gpu}"
    local OUTPUT_FILE="${OUTPUT_DIR}/${PACK_NAME}_v${API_VERSION}_${TIMESTAMP}.tar.gz"
    
    echo -e "${GREEN}[GPU 版本]${NC} 正在打包..."
    
    # 临时目录
    local TEMP_DIR=$(mktemp -d)
    local PACK_DIR="$TEMP_DIR/model-reasoning-service"
    mkdir -p "$PACK_DIR"
    
    # 核心文件
    cp docker-compose.yml "$PACK_DIR/"
    cp Dockerfile.api "$PACK_DIR/"
    cp Dockerfile.triton "$PACK_DIR/"
    cp main.py "$PACK_DIR/"
    cp VERSION "$PACK_DIR/"
    cp setup_api_key.sh "$PACK_DIR/" 2>/dev/null || cp scripts/setup_api_key.sh "$PACK_DIR/" 2>/dev/null || true
    cp README.md "$PACK_DIR/"
    
    # 测试文件
    [ -f test_system.py ] && cp test_system.py "$PACK_DIR/"
    [ -f pyproject.toml ] && cp pyproject.toml "$PACK_DIR/"
    
    # 测试图片
    if [ -d data ]; then
        mkdir -p "$PACK_DIR/data"
        cp -r data/test_image.jpg "$PACK_DIR/data/" 2>/dev/null || true
    fi
    
    # 脚本
    mkdir -p "$PACK_DIR/scripts"
    cp scripts/pack-model.sh "$PACK_DIR/scripts/" 2>/dev/null || true
    cp scripts/deploy-cpu.sh "$PACK_DIR/scripts/" 2>/dev/null || true
    cp scripts/load-gpu-images.sh "$PACK_DIR/scripts/" 2>/dev/null || true
    
    # 模型仓库结构 (不含模型文件)
    mkdir -p "$PACK_DIR/model_repository"
    
    # dali_preproc
    mkdir -p "$PACK_DIR/model_repository/dali_preproc/1"
    cp model_repository/dali_preproc/config.pbtxt "$PACK_DIR/model_repository/dali_preproc/"
    cp model_repository/dali_preproc/1/dali.py "$PACK_DIR/model_repository/dali_preproc/1/"
    
    # postproc
    mkdir -p "$PACK_DIR/model_repository/postproc/1"
    cp model_repository/postproc/config.pbtxt "$PACK_DIR/model_repository/postproc/"
    cp model_repository/postproc/1/model.py "$PACK_DIR/model_repository/postproc/1/"
    
    # dect_model (不含模型文件)
    mkdir -p "$PACK_DIR/model_repository/dect_model/1"
    cp model_repository/dect_model/config.pbtxt "$PACK_DIR/model_repository/dect_model/"
    cp model_repository/dect_model/model_version.json "$PACK_DIR/model_repository/dect_model/" 2>/dev/null || true
    
    # ensemble_model
    mkdir -p "$PACK_DIR/model_repository/ensemble_model"
    cp model_repository/ensemble_model/config.pbtxt "$PACK_DIR/model_repository/ensemble_model/"
    
    # 创建模型占位说明
    cat > "$PACK_DIR/model_repository/dect_model/1/README.md" << 'EOF'
# 模型文件

请将 ONNX 或 TensorRT 模型文件放置在此目录：

- `model.onnx` - ONNX 格式模型
- 或 `model.plan` - TensorRT 格式模型

模型输入输出要求：
- 输入名称: `images`
- 输入形状: `[batch, 3, 640, 640]` (FP32)
- 输出名称: `output0`
- 输出形状: `[batch, num_classes+4, num_detections]` (FP32)

或者使用模型发布包安装：
  ./model-vX.X.X-release.run
EOF

    # 创建 releases 目录
    mkdir -p "$PACK_DIR/releases"
    
    # 打包
    (cd "$TEMP_DIR" && tar -czf "$OUTPUT_FILE" model-reasoning-service)
    rm -rf "$TEMP_DIR"
    
    echo -e "  ${GREEN}✓${NC} $OUTPUT_FILE"
    echo "    大小: $(du -h "$OUTPUT_FILE" | cut -f1)"
}

# 打包 CPU 版本
pack_cpu() {
    local PACK_NAME="${CUSTOM_NAME:-model-reasoning-service-cpu}"
    local OUTPUT_FILE="${OUTPUT_DIR}/${PACK_NAME}_v${API_VERSION}_${TIMESTAMP}.tar.gz"
    
    echo -e "${GREEN}[CPU 版本]${NC} 正在打包..."
    
    # 临时目录
    local TEMP_DIR=$(mktemp -d)
    local PACK_DIR="$TEMP_DIR/model-reasoning-service-cpu"
    mkdir -p "$PACK_DIR"
    
    # CPU 核心文件
    cp docker-compose.cpu.yml "$PACK_DIR/"
    cp Dockerfile.cpu "$PACK_DIR/"
    cp main_cpu.py "$PACK_DIR/"
    cp cpu_inference.py "$PACK_DIR/"
    cp VERSION "$PACK_DIR/"
    cp setup_api_key.sh "$PACK_DIR/" 2>/dev/null || cp scripts/setup_api_key.sh "$PACK_DIR/" 2>/dev/null || true
    cp README.md "$PACK_DIR/"
    
    # 测试文件
    [ -f test_system.py ] && cp test_system.py "$PACK_DIR/"
    [ -f pyproject.toml ] && cp pyproject.toml "$PACK_DIR/"
    
    # 测试图片
    if [ -d data ]; then
        mkdir -p "$PACK_DIR/data"
        cp -r data/test_image.jpg "$PACK_DIR/data/" 2>/dev/null || true
    fi
    
    # 脚本
    mkdir -p "$PACK_DIR/scripts"
    cp scripts/deploy-cpu.sh "$PACK_DIR/scripts/"
    cp scripts/pack-model.sh "$PACK_DIR/scripts/" 2>/dev/null || true
    cp scripts/load-cpu-images.sh "$PACK_DIR/scripts/" 2>/dev/null || true
    
    # 模型目录结构 (用于 model_version.json)
    mkdir -p "$PACK_DIR/model_repository/dect_model/1"
    cp model_repository/dect_model/model_version.json "$PACK_DIR/model_repository/dect_model/" 2>/dev/null || true
    
    # 创建模型占位说明
    cat > "$PACK_DIR/model_repository/dect_model/1/README.md" << 'EOF'
# 模型文件

请将 ONNX 模型文件放置在此目录：

- `model.onnx` - ONNX 格式模型

或者使用模型发布包安装：
  ./model-vX.X.X-release.run

启动 CPU 服务：
  ./scripts/deploy-cpu.sh ./model_repository/dect_model/1/model.onnx
EOF

    # 创建 releases 目录
    mkdir -p "$PACK_DIR/releases"
    
    # 打包
    (cd "$TEMP_DIR" && tar -czf "$OUTPUT_FILE" model-reasoning-service-cpu)
    rm -rf "$TEMP_DIR"
    
    echo -e "  ${GREEN}✓${NC} $OUTPUT_FILE"
    echo "    大小: $(du -h "$OUTPUT_FILE" | cut -f1)"
}

# 执行打包
[ "$PACK_GPU" = true ] && pack_gpu
[ "$PACK_CPU" = true ] && pack_cpu

echo ""
echo "=========================================="
echo -e "${GREEN}  打包完成${NC}"
echo "=========================================="
echo ""
echo "发布包位置: $OUTPUT_DIR/"
echo ""

if [ "$PACK_GPU" = true ]; then
    echo "GPU 版本包含:"
    echo "  - Triton Server 配置 (docker-compose.yml)"
    echo "  - DALI 预处理 + Python 后处理"
    echo "  - 模型仓库完整配置"
    echo ""
fi

if [ "$PACK_CPU" = true ]; then
    echo "CPU 版本包含:"
    echo "  - 单容器部署 (docker-compose.cpu.yml)"
    echo "  - ONNX Runtime 推理 (无需 GPU)"
    echo "  - 一键部署脚本"
    echo ""
fi

echo -e "${YELLOW}注意: 模型文件 (.onnx/.plan) 未包含${NC}"
echo "使用模型发布包安装模型:"
echo "  ./scripts/pack-model.sh <model.onnx> <version>"
echo ""
