#!/bin/bash

# YOLOv12x SOTA训练脚本
# 针对边界框定位精度优化，特别是高度方向
# 目标：mAP@0.5:0.95 > 0.87

echo "=============================================="
echo "  YOLOv12x SOTA Training"
echo "  Target: mAP@0.5:0.95 > 0.87"
echo "=============================================="

# 激活conda环境（根据您的环境调整）
# conda activate tokenskip

# 训练参数
MODEL="yolov12x.pt"
DATA="../data/dataset.yaml"
EPOCHS=250
BATCH=16
IMG_SIZE=640
DEVICE="0"
NAME="yolo12x_sota_v2"

# 关键改进参数
BOX_LOSS_WEIGHT=7.5    # 提高bbox损失权重（从默认5.0提升）
H_WEIGHT=1.5           # 高度方向额外权重

echo ""
echo "📊 Training Configuration:"
echo "  Model: $MODEL"
echo "  Epochs: $EPOCHS"
echo "  Batch: $BATCH"
echo "  Box Loss Weight: $BOX_LOSS_WEIGHT (enhanced)"
echo "  Height Weight: $H_WEIGHT (vertical focus)"
echo ""

# 开始训练
python train_spatial_attention.py \
    --model $MODEL \
    --data $DATA \
    --epochs $EPOCHS \
    --batch $BATCH \
    --img $IMG_SIZE \
    --device $DEVICE \
    --name $NAME \
    --spatial-attention \
    --box-loss-weight $BOX_LOSS_WEIGHT \
    --h-weight $H_WEIGHT \
    --workers 8 \
    --cache \
    --patience 50 \
    --save-period 50

echo ""
echo "=============================================="
echo "  Training Complete!"
echo "=============================================="
echo ""
echo "📁 Results: runs/train/$NAME"
echo ""
echo "Next steps:"
echo "  1. python evaluate.py --weights runs/train/$NAME/weights/best.pt"
echo "  2. python test_postprocess_val.py --weights runs/train/$NAME/weights/best.pt"
echo ""
