#!/bin/bash
# 一键完成：YOLO预测 → 生成JSON → 转换为Kaggle CSV
# 用法: bash predict_and_convert.sh <weights> [conf] [device]
# 示例: bash predict_and_convert.sh runs/train/yolov12l_b64_e50_20251118_170721/weights/best.pt 0.25 6

set -e  # 出错时停止

# 参数
WEIGHTS=$1
CONF=${2:-0.25}
DEVICE=${3:-0}

if [ -z "$WEIGHTS" ]; then
    echo "❌ Usage: bash predict_and_convert.sh <weights> [conf] [device]"
    echo "   Example: bash predict_and_convert.sh runs/train/yolov12l_b64_e50_*/weights/best.pt 0.25 6"
    exit 1
fi

# 检查权重文件
if [ ! -f "$WEIGHTS" ]; then
    echo "❌ Error: Weights file not found: $WEIGHTS"
    exit 1
fi

echo "======================================================================"
echo "  YOLO → JSON → Kaggle CSV Pipeline"
echo "======================================================================"
echo ""
echo "  Weights: $WEIGHTS"
echo "  Confidence: $CONF"
echo "  Device: $DEVICE"
echo ""

# Step 1: 运行YOLO预测，生成MM格式JSON
echo "🚀 Step 1/2: Running YOLO prediction..."
python predict_json.py \
    --weights "$WEIGHTS" \
    --source ../data/images/test \
    --conf "$CONF" \
    --device "$DEVICE" \
    --output test.bbox.json

# Step 2: 使用transfer.py转换为Kaggle格式
echo ""
echo "🔄 Step 2/2: Converting to Kaggle CSV format..."
cd ../mm/work_dirs/faster-rcnn_r50_fpn_giou_20e/
python transfer.py \
    --pred "$(realpath ../../../yolo/test.bbox.json)" \
    --output "$(realpath ../../../yolo/submission.csv)"

cd - > /dev/null

echo ""
echo "======================================================================"
echo "  ✅ Pipeline Complete!"
echo "======================================================================"
echo ""
echo "📄 Generated files:"
echo "  1. test.bbox.json       - MMDetection format predictions"
echo "  2. submission.csv       - Kaggle submission file"
echo ""
echo "💡 Ready to submit:"
echo "   Upload submission.csv to Kaggle"
echo ""
