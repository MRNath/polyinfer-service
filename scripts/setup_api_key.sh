#!/bin/bash
# 生成随机 API 密钥并保存到 .env 文件

ENV_FILE=".env"

# 检查是否已存在
if [ -f "$ENV_FILE" ]; then
    echo "当前 .env 文件内容:"
    cat "$ENV_FILE"
    echo ""
    read -p "是否重新生成 API_KEY? (y/N): " confirm
    if [ "$confirm" != "y" ] && [ "$confirm" != "Y" ]; then
        echo "保持现有配置"
        exit 0
    fi
fi

# 生成随机密钥 (64 字符的十六进制字符串)
API_KEY=$(openssl rand -hex 32)

# 写入 .env 文件
cat > "$ENV_FILE" << EOF
# API 密钥
API_KEY=$API_KEY

# 端口配置 (可选，取消注释以自定义)
# API_PORT=8080
# TRITON_HTTP_PORT=8000
# TRITON_GRPC_PORT=8001
# TRITON_METRICS_PORT=8002
EOF

echo "已生成新的 API 密钥:"
echo "API_KEY=$API_KEY"
echo ""
echo "密钥已保存到 $ENV_FILE"
echo ""
echo "使用方法:"
echo "  1. 启动服务: docker compose up -d"
echo "  2. 运行测试: python test_system.py"
echo "  3. API 调用时添加 Header: X-API-Key: $API_KEY"
echo ""
echo "自定义端口 (编辑 .env):"
echo "  API_PORT=9080        # API 服务端口"
echo "  TRITON_HTTP_PORT=9000  # Triton HTTP 端口"
