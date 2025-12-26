#!/bin/bash
#
# Docker 镜像打包脚本
# 将构建好的镜像导出为文件，方便离线部署
#
# 使用方法:
#   ./scripts/pack-images.sh              # 打包所有镜像 (GPU + CPU)
#   ./scripts/pack-images.sh --gpu        # 仅打包 GPU 镜像
#   ./scripts/pack-images.sh --cpu        # 仅打包 CPU 镜像
#

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# 读取版本
API_VERSION=$(cat VERSION 2>/dev/null || echo "unknown")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# 输出目录
OUTPUT_DIR="$PROJECT_DIR/releases"
mkdir -p "$OUTPUT_DIR"

# 默认参数
PACK_GPU=false
PACK_CPU=false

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
        *)
            shift
            ;;
    esac
done

# 如果没指定，则两者都打包
if [ "$PACK_GPU" = false ] && [ "$PACK_CPU" = false ]; then
    PACK_GPU=true
    PACK_CPU=true
fi

echo ""
echo "=========================================="
echo -e "${BLUE}  Docker 镜像打包工具 v${API_VERSION}${NC}"
echo "=========================================="
echo ""

# 打包 GPU 镜像
pack_gpu_images() {
    echo -e "${GREEN}[GPU 镜像]${NC} 正在构建和打包..."
    
    # 构建镜像
    echo "  构建 API 服务镜像..."
    docker compose build api-service
    
    echo "  构建 Triton 服务镜像..."
    docker compose build triton-server
    
    # 获取镜像名称
    API_IMAGE=$(docker compose config --images | grep api-service || echo "model-reasoning-service-api-service")
    TRITON_IMAGE=$(docker compose config --images | grep triton-server || echo "model-reasoning-service-triton-server")
    
    # 导出镜像
    OUTPUT_FILE="${OUTPUT_DIR}/gpu-images_v${API_VERSION}_${TIMESTAMP}.tar.gz"
    
    echo "  导出镜像到: $(basename "$OUTPUT_FILE")"
    docker save "$API_IMAGE" "$TRITON_IMAGE" | gzip > "$OUTPUT_FILE"
    
    echo -e "  ${GREEN}✓${NC} GPU 镜像: $(du -h "$OUTPUT_FILE" | cut -f1)"
}

# 打包 CPU 镜像
pack_cpu_images() {
    echo -e "${GREEN}[CPU 镜像]${NC} 正在构建和打包..."
    
    # 构建镜像
    echo "  构建 CPU 推理服务镜像..."
    docker compose -f docker-compose.cpu.yml build
    
    # 获取镜像名称
    CPU_IMAGE=$(docker compose -f docker-compose.cpu.yml config --images | head -1 || echo "model-reasoning-service-cpu-inference")
    
    # 导出镜像
    OUTPUT_FILE="${OUTPUT_DIR}/cpu-images_v${API_VERSION}_${TIMESTAMP}.tar.gz"
    
    echo "  导出镜像到: $(basename "$OUTPUT_FILE")"
    docker save "$CPU_IMAGE" | gzip > "$OUTPUT_FILE"
    
    echo -e "  ${GREEN}✓${NC} CPU 镜像: $(du -h "$OUTPUT_FILE" | cut -f1)"
}

# 执行打包
[ "$PACK_GPU" = true ] && pack_gpu_images
[ "$PACK_CPU" = true ] && pack_cpu_images

echo ""
echo "=========================================="
echo -e "${GREEN}  镜像打包完成${NC}"
echo "=========================================="
echo ""
echo "输出位置: $OUTPUT_DIR/"
ls -lh "$OUTPUT_DIR"/*images*.tar.gz 2>/dev/null | tail -5
echo ""
echo -e "${YELLOW}运维工程师使用方法:${NC}"
echo ""
echo "1. 解压部署包后，将镜像文件放入同一目录"
echo "2. 执行加载脚本:"
echo "   ./scripts/load-gpu-images.sh ../gpu-images_*.tar.gz"
echo "   ./scripts/load-cpu-images.sh ../cpu-images_*.tar.gz"
echo ""
echo "3. 启动服务 (无需构建):"
echo "   docker compose up -d"
echo ""

