#!/bin/bash
# 超参数搜索一键脚本
# 用法: bash search_best_params.sh <weights> [device]
# 示例: bash search_best_params.sh runs/train/yolov12x_sota_v2/weights/best.pt 6

set -e

WEIGHTS=$1
DEVICE=${2:-0}

if [ -z "$WEIGHTS" ]; then
    echo "❌ Usage: bash search_best_params.sh <weights> [device]"
    echo "   Example: bash search_best_params.sh runs/train/yolov12x_*/weights/best.pt 6"
    exit 1
fi

if [ ! -f "$WEIGHTS" ]; then
    echo "❌ Error: Weights file not found: $WEIGHTS"
    exit 1
fi

echo "======================================================================"
echo "  🔍 YOLO Hyperparameter Search Pipeline"
echo "======================================================================"
echo ""
echo "  Weights: $WEIGHTS"
echo "  Device: $DEVICE"
echo ""

# 提取模型名称用于输出文件命名
MODEL_NAME=$(basename $(dirname $(dirname "$WEIGHTS")))
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_JSON="hpsearch_${MODEL_NAME}_${TIMESTAMP}.json"
OUTPUT_PLOT="hpsearch_${MODEL_NAME}_${TIMESTAMP}.png"

echo "📊 Output files:"
echo "  Results: $OUTPUT_JSON"
echo "  Plots: $OUTPUT_PLOT"
echo ""

# Step 1: 运行超参数搜索
echo "🚀 Step 1/2: Running hyperparameter search..."
echo "  This may take 10-30 minutes depending on search space..."
echo ""

python hyperparameter_search.py \
    --weights "$WEIGHTS" \
    --data ../data/dataset.yaml \
    --img 640 \
    --device "$DEVICE" \
    --conf-min 0.001 \
    --conf-max 0.5 \
    --conf-step 0.05 \
    --iou-min 0.3 \
    --iou-max 0.7 \
    --iou-step 0.05 \
    --output "$OUTPUT_JSON"

echo ""
echo "✅ Search complete!"
echo ""

# Step 2: 生成可视化
echo "📊 Step 2/2: Generating visualization..."
echo ""

python plot_hyperparameter_search.py \
    --input "$OUTPUT_JSON" \
    --output "$OUTPUT_PLOT"

echo ""
echo "======================================================================"
echo "  ✅ Hyperparameter Search Complete!"
echo "======================================================================"
echo ""

# 提取最佳参数
BEST_CONF=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['conf']:.3f}\")")
BEST_IOU=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['iou']:.2f}\")")
BEST_MAP=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['mAP']:.4f}\")")

echo "🏆 Best Parameters Found:"
echo "  Confidence: $BEST_CONF"
echo "  IoU: $BEST_IOU"
echo "  mAP@0.5: $BEST_MAP"
echo ""

echo "📁 Results saved:"
echo "  JSON: $OUTPUT_JSON"
echo "  Plots: $OUTPUT_PLOT"
echo ""

echo "💡 Next steps:"
echo ""
echo "  1. Use best parameters for prediction:"
echo "     python predict_json.py \\"
echo "       --weights $WEIGHTS \\"
echo "       --conf $BEST_CONF \\"
echo "       --iou $BEST_IOU \\"
echo "       --device $DEVICE"
echo ""
echo "  2. Or use the automated pipeline:"
echo "     bash predict_and_convert.sh $WEIGHTS $BEST_CONF $DEVICE"
echo ""
echo "  3. View the visualization:"
echo "     xdg-open $OUTPUT_PLOT  # Linux"
echo "     open $OUTPUT_PLOT      # macOS"
echo ""
echo "======================================================================"
echo ""
