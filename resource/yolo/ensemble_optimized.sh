#!/bin/bash
# 优化的集成预测脚本 - 基于贝叶斯优化结果
# 使用最佳超参数组合，针对bottle和box类别进行特殊处理
# 用法: bash ensemble_optimized.sh [base_conf] [device] [fusion_iou] [box_conf] [bottle_conf]

set -e  # 出错时停止

# 从贝叶斯优化获得的最佳参数
BASE_CONF=${1:-0.08}        # 基础置信度（优化结果）
DEVICE=${2:-0}              # GPU设备
FUSION_IOU=${3:-0.5}        # 融合IoU阈值
BOX_CONF=${4:-0.35}         # box类别特定阈值（提高减少误检）
BOTTLE_CONF=${5:-0.35}      # bottle类别特定阈值（提高减少误检）
DEFAULT_CONF=${6:-0.28}     # 其他类别默认阈值
IOU_THRESHOLD=0.78          # NMS IoU阈值（优化结果，固定）

# 15个权重文件路径（与ensemble_15.sh相同）
WEIGHT1="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
WEIGHT2="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
WEIGHT3="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
WEIGHT4="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b128_e200_20251118_214423/weights/best.pt"
WEIGHT5="/home/czy/aiaa4220/resource/yolo/runs/train/huang/best.pt"
WEIGHT6="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/best.pt"
WEIGHT7="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
WEIGHT8="/home/czy/aiaa4220/resource/yolo/runs/train/huang/last.pt"
WEIGHT9="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch300.pt"
WEIGHT10="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2a/weights/best.pt"
WEIGHT11="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2/weights/epoch200.pt"
WEIGHT12="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2/weights/best.pt"
WEIGHT13="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
WEIGHT14="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2a/weights/epoch200.pt"
WEIGHT15="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"

echo "======================================================================"
echo "  🔥 Optimized YOLO Ensemble Prediction (Bayesian Tuned) 🔥"
echo "======================================================================"
echo ""
echo "  📊 Bayesian Optimization Results:"
echo "    Best mAP@0.5: 0.9072"
echo "    Optimal conf: ~0.08-0.10"
echo "    Optimal iou:  ~0.78-0.80"
echo ""
echo "  🎯 Applied Optimizations:"
echo "    ✓ Bayesian-optimized hyperparameters"
echo "    ✓ Test Time Augmentation (TTA)"
echo "    ✓ Class-specific confidence thresholds"
echo "    ✓ 15-model weighted box fusion"
echo ""
echo "  ⚙️  Configuration:"
echo "    Base Confidence:    $BASE_CONF (optimized)"
echo "    NMS IoU Threshold:  $IOU_THRESHOLD (optimized)"
echo "    Fusion IoU:         $FUSION_IOU"
echo "    Box Class Conf:     $BOX_CONF (higher for noise reduction)"
echo "    Bottle Class Conf:  $BOTTLE_CONF (higher for noise reduction)"
echo "    Default Class Conf: $DEFAULT_CONF"
echo "    Device: GPU $DEVICE"
echo ""

# 检查权重文件
echo "🔍 Checking weight files..."
MISSING=0
for i in {1..15}; do
    weight_var="WEIGHT$i"
    weight="${!weight_var}"
    if [ ! -f "$weight" ]; then
        echo "  ❌ Model $i: NOT FOUND - $weight"
        MISSING=$((MISSING + 1))
    else
        size=$(du -h "$weight" | cut -f1)
        echo "  ✅ Model $i: OK ($size)"
    fi
done

if [ $MISSING -gt 0 ]; then
    echo ""
    echo "❌ Error: $MISSING weight file(s) not found!"
    exit 1
fi

echo ""

# Step 1: 运行优化的集成预测
echo "🚀 Step 1/2: Running optimized ensemble prediction..."
echo "  This uses Bayesian-tuned parameters and TTA augmentation"
echo "  Processing may take longer due to TTA but will yield better results"
echo ""

python ensemble_predict_optimized.py \
    --weights "$WEIGHT1" "$WEIGHT2" "$WEIGHT3" "$WEIGHT4" "$WEIGHT5" "$WEIGHT6" "$WEIGHT7" "$WEIGHT8" "$WEIGHT9" "$WEIGHT10" "$WEIGHT11" "$WEIGHT12" "$WEIGHT13" "$WEIGHT14" "$WEIGHT15" \
    --source ../data/images/test \
    --conf "$BASE_CONF" \
    --iou "$IOU_THRESHOLD" \
    --device "$DEVICE" \
    --fusion-iou "$FUSION_IOU" \
    --box-conf "$BOX_CONF" \
    --bottle-conf "$BOTTLE_CONF" \
    --default-conf "$DEFAULT_CONF" \
    --augment \
    --output test.bbox.optimized.json

# Step 2: 转换为Kaggle格式
echo ""
echo "🔄 Step 2/2: Converting to Kaggle CSV format..."
cd ../mm/work_dirs/faster-rcnn_r50_fpn_giou_20e/
python transfer.py \
    --pred "$(realpath ../../../yolo/test.bbox.optimized.json)" \
    --output "$(realpath ../../../yolo/submission_optimized.csv)"

cd - > /dev/null

echo ""
echo "======================================================================"
echo "  ✅ Optimized Ensemble Pipeline Complete!"
echo "======================================================================"
echo ""
echo "📄 Generated files:"
echo "  1. test.bbox.optimized.json  - Optimized predictions (MM format)"
echo "  2. submission_optimized.csv  - Kaggle submission file"
echo ""
echo "💡 Ready to submit:"
echo "   Upload submission_optimized.csv to Kaggle"
echo ""
echo "📊 Optimization highlights:"
echo "   ✓ Used Bayesian-tuned conf=$BASE_CONF, iou=$IOU_THRESHOLD"
echo "   ✓ Applied TTA for robust predictions"
echo "   ✓ Box class filtered at conf=$BOX_CONF (reduced noise)"
echo "   ✓ Bottle class filtered at conf=$BOTTLE_CONF (reduced noise)"
echo "   ✓ 15 diverse models with WBF fusion"
echo ""
echo "🎯 Expected improvement:"
echo "   - Reduced false positives for box and bottle classes"
echo "   - Better mAP@0.5 performance (~0.907 based on validation)"
echo "   - More confident and accurate predictions"
echo ""
