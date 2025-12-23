#!/bin/bash
# 贝叶斯优化超参数搜索
# 用法: bash bayesian_search.sh <weights> [device] [n_trials]
# 示例: bash bayesian_search.sh runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt 4 50

set -e

WEIGHTS=$1
DEVICE=${2:-0}
N_TRIALS=${3:-50}

if [ -z "$WEIGHTS" ]; then
    echo "❌ Usage: bash bayesian_search.sh <weights> [device] [n_trials]"
    echo "   Example: bash bayesian_search.sh runs/train/yolov12l_*/weights/last.pt 4 50"
    exit 1
fi

if [ ! -f "$WEIGHTS" ]; then
    echo "❌ Error: Weights file not found: $WEIGHTS"
    exit 1
fi

echo "======================================================================"
echo "  🎯 Bayesian Hyperparameter Optimization"
echo "======================================================================"
echo ""
echo "  Weights: $WEIGHTS"
echo "  Device: GPU $DEVICE"
echo "  Trials: $N_TRIALS"
echo "  Algorithm: Tree-structured Parzen Estimator (TPE)"
echo ""
echo "  Search Space:"
echo "    Confidence: [0.001, 0.4]"
echo "    IoU: [0.55, 0.95]"
echo ""

MODEL_NAME=$(basename $(dirname $(dirname "$WEIGHTS")))
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_JSON="bayesian_${MODEL_NAME}_${TIMESTAMP}.json"
OUTPUT_PLOT="bayesian_${MODEL_NAME}_${TIMESTAMP}.png"

echo "📊 Output files:"
echo "  Results: $OUTPUT_JSON"
echo "  Plots: $OUTPUT_PLOT"
echo ""

# 检查optuna是否安装
if ! python -c "import optuna" 2>/dev/null; then
    echo "⚠️  Optuna not found. Installing..."
    pip install optuna -q
fi

# 运行贝叶斯优化
echo "🚀 Starting Bayesian optimization..."
echo "  Estimated time: 15-40 minutes (depends on trials)"
echo ""

python bayesian_hyperparameter_search.py \
    --weights "$WEIGHTS" \
    --data ../data/dataset.yaml \
    --img 640 \
    --device "$DEVICE" \
    --conf-min 0.001 \
    --conf-max 0.4 \
    --iou-min 0.55 \
    --iou-max 0.95 \
    --n-trials "$N_TRIALS" \
    --output "$OUTPUT_JSON"

echo ""
echo "📊 Generating visualization..."
python plot_bayesian_search.py \
    --input "$OUTPUT_JSON" \
    --output "$OUTPUT_PLOT"

echo ""
echo "======================================================================"
echo "  ✅ Bayesian Optimization Complete!"
echo "======================================================================"
echo ""

# 提取最佳参数
BEST_CONF=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['conf']:.6f}\")")
BEST_IOU=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['iou']:.4f}\")")
BEST_MAP=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(f\"{data['best_result']['mAP']:.4f}\")")
BEST_TRIAL=$(python -c "import json; data=json.load(open('$OUTPUT_JSON')); print(data['best_result']['trial'] + 1)")

echo "🏆 Best Parameters (found at trial $BEST_TRIAL):"
echo "  Confidence: $BEST_CONF"
echo "  IoU: $BEST_IOU"
echo "  mAP@0.5: $BEST_MAP"
echo ""

echo "📁 Results:"
echo "  JSON: $OUTPUT_JSON"
echo "  Plots: $OUTPUT_PLOT"
echo ""

echo "💡 Next steps:"
echo ""
echo "  1. Use best parameters for test prediction:"
echo "     python predict_json.py \\"
echo "       --weights $WEIGHTS \\"
echo "       --conf $BEST_CONF \\"
echo "       --iou $BEST_IOU \\"
echo "       --device $DEVICE"
echo ""
echo "  2. Or use automated pipeline:"
echo "     bash predict_and_convert.sh $WEIGHTS $BEST_CONF $DEVICE"
echo ""
echo "  3. View visualization:"
echo "     xdg-open $OUTPUT_PLOT"
echo ""
echo "======================================================================"
echo ""
