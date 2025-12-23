#!/bin/bash
# 🚀 YOLOv12 增强预测 - 快速测试脚本
# 使用方法：bash run_enhanced_predict.sh

echo "=================================="
echo "🚀 YOLOv12 Enhanced Prediction"
echo "=================================="
echo ""

# ========== 配置区域 ==========
# 请根据实际情况修改以下路径

# 模型权重路径（支持多个）
WEIGHTS=(

"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b128_e200_20251118_214423/weights/best.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/huang/best.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/best.pt"
"/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"

)

# 测试图片目录
SOURCE="../data/images/test"

# 输出文件名
OUTPUT="test.bbox.enhanced.json"

# TTA配置
ENABLE_TTA=true
TTA_SCALES="640 800 1024"
TTA_FLIP=true
TTA_BRIGHTNESS=false
TTA_ROTATE=false

# 其他参数
CONF=0.01
IOU=0.55
FUSION_IOU=0.65
DEVICE="0"
MAX_DET=300

# ========== 自动构建命令 ==========
CMD="python ensemble_predict_enhanced.py"

# 添加权重
WEIGHTS_STR=""
for weight in "${WEIGHTS[@]}"; do
    WEIGHTS_STR="$WEIGHTS_STR $weight"
done
CMD="$CMD --weights$WEIGHTS_STR"

# 添加基础参数
CMD="$CMD --source $SOURCE"
CMD="$CMD --output $OUTPUT"
CMD="$CMD --conf $CONF"
CMD="$CMD --iou $IOU"
CMD="$CMD --fusion-iou $FUSION_IOU"
CMD="$CMD --device $DEVICE"
CMD="$CMD --max-det $MAX_DET"

# 添加TTA参数
if [ "$ENABLE_TTA" = true ]; then
    CMD="$CMD --enable-tta"
    CMD="$CMD --tta-scales $TTA_SCALES"
    
    if [ "$TTA_FLIP" = true ]; then
        CMD="$CMD --tta-flip"
    fi
    
    if [ "$TTA_BRIGHTNESS" = true ]; then
        CMD="$CMD --tta-brightness"
    fi
    
    if [ "$TTA_ROTATE" = true ]; then
        CMD="$CMD --tta-rotate"
    fi
fi

# ========== 显示配置 ==========
echo "📊 Configuration:"
echo "  Models: ${#WEIGHTS[@]}"
for i in "${!WEIGHTS[@]}"; do
    echo "    $((i+1)). ${WEIGHTS[$i]}"
done
echo ""
echo "  Test Images: $SOURCE"
echo "  Output: $OUTPUT"
echo "  Confidence: $CONF"
echo "  Fusion IoU: $FUSION_IOU"
echo "  Device: GPU $DEVICE"
echo ""
echo "✨ TTA Settings:"
echo "  Enabled: $ENABLE_TTA"
if [ "$ENABLE_TTA" = true ]; then
    echo "  Scales: $TTA_SCALES"
    echo "  Flip: $TTA_FLIP"
    echo "  Brightness: $TTA_BRIGHTNESS"
    echo "  Rotate: $TTA_ROTATE"
fi
echo ""
echo "=================================="
echo ""

# ========== 执行推理 ==========
echo "🚀 Executing command:"
echo "$CMD"
echo ""
echo "⏳ Starting inference..."
echo ""

# 记录开始时间
START_TIME=$(date +%s)

# 执行命令
eval $CMD

# 记录结束时间
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "=================================="
echo "✅ Prediction Complete!"
echo "=================================="
echo "⏱️  Total time: ${ELAPSED}s"
echo "📄 Output file: $OUTPUT"
echo ""
echo "💡 Next steps:"
echo "  1. Run: python transfer.py $OUTPUT"
echo "  2. Submit submission.csv to Kaggle"
echo ""

# ========== 可选：自动转换格式 ==========
read -p "🔄 Convert to Kaggle format now? (y/n): " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "🔄 Converting to submission.csv..."
    python transfer.py $OUTPUT
    
    if [ $? -eq 0 ]; then
        echo "✅ Conversion complete!"
        echo "📄 File ready: submission.csv"
    else
        echo "❌ Conversion failed!"
    fi
fi

echo ""
echo "🎉 All done!"
