#!/bin/bash
# 快速超参数搜索（粗粒度）
# 用法: bash quick_search_params.sh <weights> [device]
# 适合快速测试，搜索点较少

set -e

WEIGHTS=$1
DEVICE=${2:-0}

if [ -z "$WEIGHTS" ]; then
    echo "❌ Usage: bash quick_search_params.sh <weights> [device]"
    echo "   Example: bash quick_search_params.sh runs/train/yolov12x_*/weights/best.pt 6"
    exit 1
fi

if [ ! -f "$WEIGHTS" ]; then
    echo "❌ Error: Weights file not found: $WEIGHTS"
    exit 1
fi

echo "======================================================================"
echo "  ⚡ YOLO Quick Hyperparameter Search"
echo "======================================================================"
echo ""
echo "  Weights: $WEIGHTS"
echo "  Device: $DEVICE"
echo "  Mode: QUICK (fewer search points)"
echo ""

MODEL_NAME=$(basename $(dirname $(dirname "$WEIGHTS")))
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_JSON="quick_hpsearch_${MODEL_NAME}_${TIMESTAMP}.json"
OUTPUT_PLOT="quick_hpsearch_${MODEL_NAME}_${TIMESTAMP}.png"

echo "🚀 Running quick search..."
echo "  Search space: conf [0.01-0.4] step 0.1, iou [0.3-0.6] step 0.1"
echo "  Estimated time: 3-5 minutes"
echo ""

python hyperparameter_search.py \
    --weights "$WEIGHTS" \
    --data ../data/dataset.yaml \
    --img 640 \
    --device "$DEVICE" \
    --conf-min 0.01 \
    --conf-max 0.4 \
    --conf-step 0.1 \
    --iou-min 0.3 \
    --iou-max 0.6 \
    --iou-step 0.1 \
    --output "$OUTPUT_JSON"

echo ""
echo "📊 Generating visualization..."
python plot_hyperparameter_search.py \
    --input "$OUTPUT_JSON" \
    --output "$OUTPUT_PLOT"

echo ""
echo "======================================================================"
echo "  ✅ Quick Search Complete!"
echo "======================================================================"
echo ""

BEST_CONF=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['conf']:.3f}\")")
BEST_IOU=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['iou']:.2f}\")")
BEST_MAP=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['mAP']:.4f}\")")

echo "🏆 Best Parameters (from quick search):"
echo "  Confidence: $BEST_CONF"
echo "  IoU: $BEST_IOU"
echo "  mAP@0.5: $BEST_MAP"
echo ""

echo "💡 Recommended next steps:"
echo ""
echo "  1. For better precision, run fine-grained search around best values:"
echo "     python hyperparameter_search.py \\"
echo "       --weights $WEIGHTS \\"
echo "       --conf-min $(python -c "print(max(0.001, $BEST_CONF - 0.1))") \\"
echo "       --conf-max $(python -c "print(min(0.5, $BEST_CONF + 0.1))") \\"
echo "       --conf-step 0.02 \\"
echo "       --iou-min $(python -c "print(max(0.2, $BEST_IOU - 0.1))") \\"
echo "       --iou-max $(python -c "print(min(0.8, $BEST_IOU + 0.1))") \\"
echo "       --iou-step 0.02 \\"
echo "       --device $DEVICE"
echo ""
echo "  2. Or use these parameters directly:"
echo "     bash predict_and_convert.sh $WEIGHTS $BEST_CONF $DEVICE"
echo ""
