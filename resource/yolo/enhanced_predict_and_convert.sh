#!/bin/bash
# 🚀 一键完成：增强版YOLO预测 → 生成JSON → 转换为Kaggle CSV
# 特性：多尺度TTA + 集成学习 + 自动转换
# 用法: bash enhanced_predict_and_convert.sh
# 高级用法: bash enhanced_predict_and_convert.sh --custom-config

set -e  # 出错时停止

echo "======================================================================"
echo "  🚀 Enhanced YOLO Pipeline with TTA"
echo "  预测 → TTA增强 → 框融合 → 生成CSV"
echo "======================================================================"
echo ""

# ========== 配置区域（按需修改）==========

# 🎯 选择预设模式（1=快速, 2=推荐, 3=极限）
MODE=${1:-2}

# 模型权重（支持多个）
WEIGHTS=(
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b128_e200_20251118_214423/weights/best.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/huang/best.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/best.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"

)

# 测试图片路径
SOURCE="../data/images/test"

# 输出文件
JSON_OUTPUT="test.bbox.enhanced.json"
CSV_OUTPUT="submission_enhanced.csv"

# 转换脚本路径
TRANSFER_SCRIPT="../mm/work_dirs/faster-rcnn_r50_fpn_giou_20e/transfer.py"
TEST_JSON="../data/test.json"

# GPU设备
DEVICE="1"

# ========== 模式配置 ==========
case $MODE in
    1)
        MODE_NAME="快速验证模式"
        TTA_SCALES="640 800"
        TTA_FLIP=""
        TTA_BRIGHTNESS=""
        TTA_ROTATE=""
        CONF=0.20
        FUSION_IOU=0.5
        MAX_DET=300
        ;;
    2)
        MODE_NAME="推荐提交模式（默认）"
        TTA_SCALES="640 800 1024"
        TTA_FLIP="--tta-flip"
        TTA_BRIGHTNESS=""
        TTA_ROTATE=""
        CONF=0.20
        FUSION_IOU=0.5
        MAX_DET=300
        ;;
    3)
        MODE_NAME="极限性能模式"
        TTA_SCALES="640 800 1024 1280"
        TTA_FLIP="--tta-flip"
        TTA_BRIGHTNESS="--tta-brightness"
        TTA_ROTATE="--tta-rotate"
        CONF=0.01
        FUSION_IOU=0.45
        MAX_DET=500
        ;;
    *)
        echo "❌ Invalid mode: $MODE (use 1, 2, or 3)"
        exit 1
        ;;
esac

# ========== 显示配置 ==========
echo "📊 Configuration:"
echo "  Mode: $MODE_NAME"
echo "  Models: ${#WEIGHTS[@]}"
for i in "${!WEIGHTS[@]}"; do
    if [ -f "${WEIGHTS[$i]}" ]; then
        echo "    ✓ $((i+1)). $(basename ${WEIGHTS[$i]})"
    else
        echo "    ❌ $((i+1)). ${WEIGHTS[$i]} (NOT FOUND)"
        echo ""
        echo "❌ Error: Model weight not found!"
        echo "Please update WEIGHTS array in this script."
        exit 1
    fi
done
echo ""
echo "  Test Images: $SOURCE"
echo "  TTA Scales: $TTA_SCALES"
echo "  TTA Flip: $([ -n "$TTA_FLIP" ] && echo "✓ Enabled" || echo "✗ Disabled")"
echo "  TTA Brightness: $([ -n "$TTA_BRIGHTNESS" ] && echo "✓ Enabled" || echo "✗ Disabled")"
echo "  TTA Rotate: $([ -n "$TTA_ROTATE" ] && echo "✓ Enabled" || echo "✗ Disabled")"
echo "  Confidence: $CONF"
echo "  Fusion IoU: $FUSION_IOU"
echo "  Device: GPU $DEVICE"
echo ""
echo "  Output JSON: $JSON_OUTPUT"
echo "  Output CSV: $CSV_OUTPUT"
echo ""
echo "======================================================================"
echo ""

# 检查必要文件
if [ ! -d "$SOURCE" ]; then
    echo "❌ Error: Test images directory not found: $SOURCE"
    exit 1
fi

if [ ! -f "$TRANSFER_SCRIPT" ]; then
    echo "❌ Error: Transfer script not found: $TRANSFER_SCRIPT"
    exit 1
fi

# ========== Step 1: 运行增强版YOLO预测 ==========
echo "🚀 Step 1/2: Running Enhanced YOLO Prediction with TTA..."
echo ""

# 构建权重参数
WEIGHTS_ARGS=""
for weight in "${WEIGHTS[@]}"; do
    WEIGHTS_ARGS="$WEIGHTS_ARGS --weights $weight"
done

# 执行预测
START_TIME=$(date +%s)

python ensemble_predict_enhanced.py \
    $WEIGHTS_ARGS \
    --source "$SOURCE" \
    --enable-tta \
    --tta-scales $TTA_SCALES \
    $TTA_FLIP \
    $TTA_BRIGHTNESS \
    $TTA_ROTATE \
    --conf $CONF \
    --iou 0.55 \
    --fusion-iou $FUSION_IOU \
    --device "$DEVICE" \
    --max-det $MAX_DET \
    --output "$JSON_OUTPUT"

PRED_TIME=$(($(date +%s) - START_TIME))

# 检查JSON是否生成
if [ ! -f "$JSON_OUTPUT" ]; then
    echo ""
    echo "❌ Error: Failed to generate $JSON_OUTPUT"
    exit 1
fi

echo ""
echo "✅ Prediction complete! (${PRED_TIME}s)"
echo ""

# ========== Step 2: 转换为Kaggle CSV格式 ==========
echo "======================================================================"
echo "🔄 Step 2/2: Converting to Kaggle CSV format..."
echo ""

START_TIME=$(date +%s)

# 获取JSON的绝对路径
JSON_ABS_PATH=$(realpath "$JSON_OUTPUT")

# 转换为CSV
python "$TRANSFER_SCRIPT" \
    --pred "$JSON_ABS_PATH" \
    --test "$TEST_JSON" \
    --output "$CSV_OUTPUT"

CONVERT_TIME=$(($(date +%s) - START_TIME))

# 检查CSV是否生成
if [ ! -f "$CSV_OUTPUT" ]; then
    echo ""
    echo "❌ Error: Failed to generate $CSV_OUTPUT"
    exit 1
fi

echo ""
echo "✅ Conversion complete! (${CONVERT_TIME}s)"
echo ""

# ========== 完成 ==========
TOTAL_TIME=$((PRED_TIME + CONVERT_TIME))

echo "======================================================================"
echo "  ✅ Pipeline Complete!"
echo "======================================================================"
echo ""
echo "⏱️  Time Summary:"
echo "  - Prediction: ${PRED_TIME}s"
echo "  - Conversion: ${CONVERT_TIME}s"
echo "  - Total: ${TOTAL_TIME}s"
echo ""
echo "📄 Generated Files:"
echo "  1. $JSON_OUTPUT  - Enhanced predictions (JSON)"
echo "  2. $CSV_OUTPUT  - Kaggle submission (CSV)"
echo ""

# 显示CSV文件信息
if command -v wc &> /dev/null; then
    CSV_LINES=$(wc -l < "$CSV_OUTPUT")
    echo "📊 CSV Statistics:"
    echo "  - Total rows: $CSV_LINES (including header)"
    echo "  - Test images: $((CSV_LINES - 1))"
    echo ""
fi

echo "🎉 Ready to Submit:"
echo "  Upload '$CSV_OUTPUT' to Kaggle!"
echo ""
echo "💡 Tips:"
echo "  - Review predictions: head -n 5 $CSV_OUTPUT"
echo "  - Check file size: ls -lh $CSV_OUTPUT"
echo "  - Validate format: python -c \"import pandas as pd; print(pd.read_csv('$CSV_OUTPUT').head())\""
echo ""
echo "======================================================================"
