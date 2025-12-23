#!/bin/bash
# YOLOv12x SOTA - 一键启动脚本
# 针对您的 A800 80GB GPU 优化配置

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  🚀 YOLOv12x SOTA Training - Optimized for A800 80GB        ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

# ==================== A800 优化配置 ====================
# 您有 A800 80GB，可以使用更大的配置！

EPOCHS=300
BATCH=64              # A800 80GB 可以用更大 batch！(原来是8)
IMG_SIZE=640         # 保持高分辨率
DEVICE="2,3"            # 单卡 (如果要多卡改成 "0,1,2,3")

echo "📊 优化配置 (针对 A800 80GB):"
echo "   Batch size: $BATCH (提升至16)"
echo "   Image size: ${IMG_SIZE}"
echo "   Expected GPU memory: ~45-50 GB"
echo "   Expected training time: ~100-120 hours"
echo ""

# 检查预训练权重
if [ ! -f "yolov12x.pt" ]; then
    echo "📥 下载 YOLOv12x 预训练权重..."
    wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov12x.pt || \
    echo "⚠️  无法下载，将从头训练（可能需要更多 epochs）"
fi

# 开始训练
nohup python -u train_yolo12x_sota.py \
    --config yolo12x_sota.yaml \
    --pretrained yolov12x.pt \
    --data ../data/dataset.yaml \
    --epochs $EPOCHS \
    --batch $BATCH \
    --img $IMG_SIZE \
    --device $DEVICE \
    --workers 16 \
    --optimizer AdamW \
    --lr0 0.001 \
    --lrf 0.001 \
    --weight-decay 0.0001 \
    --hsv-h 0.02 \
    --hsv-s 0.8 \
    --hsv-v 0.5 \
    --degrees 10.0 \
    --translate 0.2 \
    --scale 0.9 \
    --shear 2.0 \
    --mosaic 1.0 \
    --mixup 0.15 \
    --copy-paste 0.3 \
    --patience 100 \
    --save-period 20 \
    --close-mosaic 20 \
    --project runs/train \
    --name yolo12x_sota_$(date +"%Y%m%d_%H%M%S") \
    --cache \
    --amp \
    > yolo12x_sota_train.log 2>&1 &

PID=$!

echo ""
echo "✅ 训练已启动！"
echo "   PID: $PID"
echo "   日志: yolo12x_sota_train.log"
echo ""
echo "💡 监控训练:"
echo "   tail -f yolo12x_sota_train.log"
echo ""
echo "💡 停止训练:"
echo "   kill $PID"
echo ""
echo "🎯 预期结果:"
echo "   - mAP50: 0.75-0.82"
echo "   - mAP50-95: 0.55-0.65"
echo "   - 训练时间: ~100-120 hours"
echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  Happy Training! 加油！ 🚀                                    ║"
echo "╚════════════════════════════════════════════════════════════════╝"
