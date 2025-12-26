#!/bin/bash
#
# CPU 镜像加载脚本
# 用于在离线环境加载预构建的 Docker 镜像
#
# 使用方法:
#   ./scripts/load-cpu-images.sh [镜像文件路径]
#

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# 查找镜像文件
IMAGE_FILE="$1"

if [ -z "$IMAGE_FILE" ]; then
    # 自动查找镜像文件
    IMAGE_FILE=$(ls -t "$PROJECT_DIR"/cpu-images_v*.tar.gz 2>/dev/null | head -1)
    [ -z "$IMAGE_FILE" ] && IMAGE_FILE=$(ls -t "$PROJECT_DIR"/../cpu-images_v*.tar.gz 2>/dev/null | head -1)
fi

if [ -z "$IMAGE_FILE" ] || [ ! -f "$IMAGE_FILE" ]; then
    echo -e "${RED}错误: 未找到 CPU 镜像文件${NC}"
    echo ""
    echo "请指定镜像文件路径:"
    echo "  $0 /path/to/cpu-images_v1.0.0_*.tar.gz"
    exit 1
fi

echo ""
echo "正在加载镜像: $(basename "$IMAGE_FILE")"
echo "文件大小: $(du -h "$IMAGE_FILE" | cut -f1)"
echo ""

gunzip -c "$IMAGE_FILE" | docker load

echo ""
echo -e "${GREEN}✓ CPU 镜像加载完成${NC}"
echo ""
echo "现在可以启动服务 (使用 --no-build 跳过构建):"
echo "  docker compose -f docker-compose.cpu.yml up -d --no-build"
echo ""
