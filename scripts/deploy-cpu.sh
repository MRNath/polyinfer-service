#!/bin/bash
#
# CPU 版本容灾部署脚本
# 用于在无 GPU 的节点上快速部署推理服务
#
# 使用方法:
#   ./deploy-cpu.sh [MODEL_PATH] [API_PORT]
#
# 示例:
#   ./deploy-cpu.sh ./model.onnx 8080
#   ./deploy-cpu.sh /path/to/model.onnx
#

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# 默认参数
DEFAULT_MODEL_PATH="./model_repository/dect_model/1/model.onnx"
DEFAULT_API_PORT="8080"

# 解析参数
MODEL_PATH="${1:-$DEFAULT_MODEL_PATH}"
API_PORT="${2:-$DEFAULT_API_PORT}"

echo ""
echo "=========================================="
echo -e "${GREEN}  CPU 版本容灾部署工具${NC}"
echo "=========================================="
echo ""

# 检查模型文件
check_model() {
    if [ ! -f "$MODEL_PATH" ]; then
        echo -e "${RED}错误: 模型文件不存在: $MODEL_PATH${NC}"
        echo ""
        echo "使用方法:"
        echo "  $0 [MODEL_PATH] [API_PORT]"
        echo ""
        echo "示例:"
        echo "  $0 ./model.onnx 8080"
        echo "  $0 /path/to/your/model.onnx"
        echo ""
        exit 1
    fi
    echo -e "${GREEN}✓${NC} 模型文件: $MODEL_PATH"
}

# 检查或生成 API_KEY
check_api_key() {
    if [ -f "$PROJECT_DIR/.env" ]; then
        source "$PROJECT_DIR/.env"
    fi
    
    if [ -z "$API_KEY" ]; then
        echo -e "${YELLOW}未找到 API_KEY，正在生成...${NC}"
        API_KEY=$(openssl rand -hex 32 2>/dev/null || head -c 64 /dev/urandom | xxd -p | tr -d '\n' | head -c 64)
        echo "API_KEY=$API_KEY" > "$PROJECT_DIR/.env"
        echo "API_PORT=$API_PORT" >> "$PROJECT_DIR/.env"
        echo -e "${GREEN}✓${NC} API_KEY 已生成并保存到 .env"
    else
        echo -e "${GREEN}✓${NC} API_KEY 已存在"
    fi
}

# 复制模型文件到标准位置
prepare_model() {
    TARGET_MODEL="$PROJECT_DIR/model_repository/dect_model/1/model.onnx"
    
    if [ "$MODEL_PATH" != "$TARGET_MODEL" ]; then
        mkdir -p "$(dirname "$TARGET_MODEL")"
        echo "正在复制模型文件到: $TARGET_MODEL"
        cp "$MODEL_PATH" "$TARGET_MODEL"
        echo -e "${GREEN}✓${NC} 模型文件已就位"
    else
        echo -e "${GREEN}✓${NC} 模型文件位置正确"
    fi
}

# 构建镜像
build_image() {
    echo ""
    echo "正在构建 CPU 推理容器..."
    docker compose -f docker-compose.cpu.yml build --quiet
    echo -e "${GREEN}✓${NC} 镜像构建完成"
}

# 停止旧容器
stop_existing() {
    if docker compose -f docker-compose.cpu.yml ps -q 2>/dev/null | grep -q .; then
        echo "正在停止现有容器..."
        docker compose -f docker-compose.cpu.yml down --remove-orphans
    fi
}

# 启动服务
start_service() {
    echo ""
    echo "正在启动服务..."
    export API_PORT
    docker compose -f docker-compose.cpu.yml up -d
    echo -e "${GREEN}✓${NC} 服务已启动"
}

# 等待服务就绪
wait_for_ready() {
    echo ""
    echo "等待服务就绪..."
    for i in {1..30}; do
        if curl -s "http://localhost:$API_PORT/health" > /dev/null 2>&1; then
            echo -e "${GREEN}✓${NC} 服务就绪"
            return 0
        fi
        sleep 1
        printf "."
    done
    echo ""
    echo -e "${RED}警告: 服务启动超时，请检查日志${NC}"
    return 1
}

# 显示部署信息
show_info() {
    echo ""
    echo "=========================================="
    echo -e "${GREEN}  部署完成${NC}"
    echo "=========================================="
    echo ""
    echo "服务地址: http://localhost:$API_PORT"
    echo "API 密钥: $API_KEY"
    echo ""
    echo "健康检查:"
    echo "  curl http://localhost:$API_PORT/health"
    echo ""
    echo "推理测试:"
    echo "  curl -X POST http://localhost:$API_PORT/predict \\"
    echo "    -H 'X-API-Key: $API_KEY' \\"
    echo "    -H 'Content-Type: application/json' \\"
    echo "    -d '{\"url\": \"https://example.com/image.jpg\"}'"
    echo ""
    echo "查看日志:"
    echo "  docker compose -f docker-compose.cpu.yml logs -f"
    echo ""
    echo "停止服务:"
    echo "  docker compose -f docker-compose.cpu.yml down"
    echo ""
}

# 主流程
main() {
    check_model
    check_api_key
    prepare_model
    stop_existing
    build_image
    start_service
    wait_for_ready
    show_info
}

main
