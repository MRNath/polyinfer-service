#!/bin/bash
#
# 模型发布打包脚本
# 为 AI 工程师创建自解压模型发布包
#
# 使用方法:
#   ./scripts/pack-model.sh <model.onnx> <version> [description]
#
# 示例:
#   ./scripts/pack-model.sh ./best.onnx 1.2.0 "新增检测类别"
#
# 输出:
#   releases/model-v1.2.0-release.run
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

# 参数解析
MODEL_FILE="$1"
VERSION="$2"
DESCRIPTION="${3:-Model update}"

# 验证参数
if [ -z "$MODEL_FILE" ] || [ -z "$VERSION" ]; then
    echo -e "${RED}错误: 缺少参数${NC}"
    echo ""
    echo "使用方法:"
    echo "  $0 <model.onnx> <version> [description]"
    echo ""
    echo "示例:"
    echo "  $0 ./best.onnx 1.2.0 \"新增检测类别\""
    echo ""
    exit 1
fi

# 验证模型文件
if [ ! -f "$MODEL_FILE" ]; then
    echo -e "${RED}错误: 模型文件不存在: $MODEL_FILE${NC}"
    exit 1
fi

# 创建输出目录
RELEASE_DIR="$PROJECT_DIR/releases"
mkdir -p "$RELEASE_DIR"

# 临时打包目录
TEMP_DIR=$(mktemp -d)
PACKAGE_NAME="model-v${VERSION}-release"

echo ""
echo "=========================================="
echo -e "${BLUE}  模型发布包打包工具${NC}"
echo "=========================================="
echo ""
echo "模型文件: $MODEL_FILE"
echo "版本: $VERSION"
echo "描述: $DESCRIPTION"
echo ""

# 复制模型文件
echo "正在复制模型文件..."
cp "$MODEL_FILE" "$TEMP_DIR/model.onnx"

# 生成版本元数据
echo "正在生成版本元数据..."
RELEASE_DATE=$(date +%Y-%m-%d)
cat > "$TEMP_DIR/model_version.json" << EOF
{
  "version": "${VERSION}",
  "release_date": "${RELEASE_DATE}",
  "description": "${DESCRIPTION}",
  "input_size": [640, 640],
  "classes": ["target"],
  "conf_threshold": 0.25,
  "min_api_version": "1.0.0"
}
EOF

# 生成安装脚本
echo "正在生成安装脚本..."
cat > "$TEMP_DIR/install.sh" << 'INSTALL_SCRIPT'
#!/bin/bash
#
# 模型安装脚本 (由发布包自动执行)
#

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 解压目录 (自解压包会设置这个变量)
EXTRACT_DIR="${EXTRACT_DIR:-$(dirname "$0")}"

# 目标路径 (可通过环境变量覆盖)
TARGET_DIR="${TARGET_DIR:-$(pwd)}"
MODEL_REPO="${TARGET_DIR}/model_repository/dect_model"
BACKUP_DIR="${TARGET_DIR}/backups"

echo ""
echo "=========================================="
echo -e "${GREEN}  模型安装${NC}"
echo "=========================================="
echo ""

# 读取版本信息
if [ -f "$EXTRACT_DIR/model_version.json" ]; then
    VERSION=$(grep -o '"version": *"[^"]*"' "$EXTRACT_DIR/model_version.json" | cut -d'"' -f4)
    DESCRIPTION=$(grep -o '"description": *"[^"]*"' "$EXTRACT_DIR/model_version.json" | cut -d'"' -f4)
    echo "新版本: $VERSION"
    echo "描述: $DESCRIPTION"
fi

# 检查目标目录
if [ ! -d "$TARGET_DIR" ]; then
    echo -e "${RED}错误: 目标目录不存在: $TARGET_DIR${NC}"
    echo "请在项目根目录运行此脚本，或设置 TARGET_DIR 环境变量"
    exit 1
fi

# 创建必要目录
mkdir -p "$MODEL_REPO/1"
mkdir -p "$BACKUP_DIR"

# 备份当前模型
if [ -f "$MODEL_REPO/1/model.onnx" ]; then
    BACKUP_NAME="model-backup-$(date +%Y%m%d-%H%M%S).onnx"
    echo ""
    echo -e "${YELLOW}备份当前模型到: backups/$BACKUP_NAME${NC}"
    cp "$MODEL_REPO/1/model.onnx" "$BACKUP_DIR/$BACKUP_NAME"
    
    # 同时备份版本信息
    if [ -f "$MODEL_REPO/model_version.json" ]; then
        cp "$MODEL_REPO/model_version.json" "$BACKUP_DIR/model_version-backup-$(date +%Y%m%d-%H%M%S).json"
    fi
fi

# 安装新模型
echo ""
echo "正在安装新模型..."
cp "$EXTRACT_DIR/model.onnx" "$MODEL_REPO/1/model.onnx"
cp "$EXTRACT_DIR/model_version.json" "$MODEL_REPO/model_version.json"

# 确保模型文件有正确的读取权限 (CPU 版本需要)
chmod 644 "$MODEL_REPO/1/model.onnx"
chmod 644 "$MODEL_REPO/model_version.json"

# 同时复制到容器挂载位置 (如果适用)
if [ -d "/app" ]; then
    cp "$EXTRACT_DIR/model.onnx" "/app/model.onnx" 2>/dev/null || true
    cp "$EXTRACT_DIR/model_version.json" "/app/model_version.json" 2>/dev/null || true
    chmod 644 "/app/model.onnx" 2>/dev/null || true
    chmod 644 "/app/model_version.json" 2>/dev/null || true
fi

echo -e "${GREEN}✓ 模型安装成功${NC}"
echo ""
echo "模型路径: $MODEL_REPO/1/model.onnx"
echo "版本信息: $MODEL_REPO/model_version.json"
echo ""

# 提示重启服务
echo "=========================================="
echo -e "${YELLOW}提示: 请重启服务以加载新模型${NC}"
echo ""
echo "  GPU 版本: docker compose restart"
echo "  CPU 版本: docker compose -f docker-compose.cpu.yml restart"
echo ""
echo "验证版本:"
echo "  curl http://localhost:8080/version"
echo "=========================================="
INSTALL_SCRIPT

chmod +x "$TEMP_DIR/install.sh"

# 生成回滚脚本
cat > "$TEMP_DIR/rollback.sh" << 'ROLLBACK_SCRIPT'
#!/bin/bash
#
# 模型回滚脚本
#

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

TARGET_DIR="${TARGET_DIR:-$(pwd)}"
BACKUP_DIR="${TARGET_DIR}/backups"
MODEL_REPO="${TARGET_DIR}/model_repository/dect_model"

echo ""
echo "=========================================="
echo -e "${YELLOW}  模型回滚${NC}"
echo "=========================================="
echo ""

# 列出可用备份
echo "可用备份:"
ls -la "$BACKUP_DIR"/*.onnx 2>/dev/null || echo "  (无备份)"
echo ""

# 获取最新备份
LATEST_BACKUP=$(ls -t "$BACKUP_DIR"/model-backup-*.onnx 2>/dev/null | head -1)

if [ -z "$LATEST_BACKUP" ]; then
    echo -e "${RED}错误: 没有找到可用的备份${NC}"
    exit 1
fi

echo "将回滚到: $LATEST_BACKUP"
read -p "确认回滚? (y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    cp "$LATEST_BACKUP" "$MODEL_REPO/1/model.onnx"
    echo -e "${GREEN}✓ 回滚成功${NC}"
    echo ""
    echo "请重启服务: docker compose restart"
else
    echo "取消回滚"
fi
ROLLBACK_SCRIPT

chmod +x "$TEMP_DIR/rollback.sh"

# 创建自解压包
echo "正在创建自解压包..."
OUTPUT_FILE="$RELEASE_DIR/${PACKAGE_NAME}.run"

# 创建自解压头部
cat > "$OUTPUT_FILE" << 'HEADER'
#!/bin/bash
#
# 模型发布自解压包
# 直接运行此脚本即可安装模型
#
# 用法:
#   ./model-vX.X.X-release.run           # 安装模型
#   ./model-vX.X.X-release.run --extract # 仅解压，不安装
#   ./model-vX.X.X-release.run --rollback # 回滚到上一版本
#

set -e

ARCHIVE_START=$(awk '/^__ARCHIVE_START__$/{print NR + 1; exit 0; }' "$0")

if [ "$1" = "--extract" ]; then
    EXTRACT_DIR="./model-release-extract"
    mkdir -p "$EXTRACT_DIR"
    tail -n +$ARCHIVE_START "$0" | tar xz -C "$EXTRACT_DIR"
    echo "已解压到: $EXTRACT_DIR"
    exit 0
fi

# 创建临时目录解压
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

tail -n +$ARCHIVE_START "$0" | tar xz -C "$TEMP_DIR"

if [ "$1" = "--rollback" ]; then
    export TARGET_DIR="${TARGET_DIR:-$(pwd)}"
    bash "$TEMP_DIR/rollback.sh"
else
    export EXTRACT_DIR="$TEMP_DIR"
    export TARGET_DIR="${TARGET_DIR:-$(pwd)}"
    bash "$TEMP_DIR/install.sh"
fi

exit 0

__ARCHIVE_START__
HEADER

# 追加压缩包
(cd "$TEMP_DIR" && tar czf - .) >> "$OUTPUT_FILE"
chmod +x "$OUTPUT_FILE"

# 清理临时目录
rm -rf "$TEMP_DIR"

# 获取文件大小
FILE_SIZE=$(du -h "$OUTPUT_FILE" | cut -f1)

echo ""
echo "=========================================="
echo -e "${GREEN}  打包完成${NC}"
echo "=========================================="
echo ""
echo "发布包: $OUTPUT_FILE"
echo "大小: $FILE_SIZE"
echo ""
echo "分发给运维工程师后，执行:"
echo -e "  ${BLUE}chmod +x ${PACKAGE_NAME}.run${NC}"
echo -e "  ${BLUE}./${PACKAGE_NAME}.run${NC}"
echo ""
echo "其他选项:"
echo "  ./${PACKAGE_NAME}.run --extract   # 仅解压"
echo "  ./${PACKAGE_NAME}.run --rollback  # 回滚"
echo ""
