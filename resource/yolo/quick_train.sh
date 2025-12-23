#!/bin/bash
# 快速训练脚本 - 使用nohup后台运行，支持多卡训练

MODEL=${1:-yolov11m.pt}
EPOCHS=${2:-100}
BATCH=${3:-16}
DEVICE=${4:-0}  # 新增：支持指定GPU，默认使用GPU 0，多卡用逗号分隔如 "0,1,2,3"

# 生成唯一的实验名称（时间戳）
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MODEL_NAME=$(basename $MODEL .pt)
EXP_NAME="${MODEL_NAME}_b${BATCH}_e${EPOCHS}_${TIMESTAMP}"

echo "======================================================================"
echo "  Starting YOLOv11/v12 Training in Background"
echo "======================================================================"
echo ""
echo "Configuration:"
echo "  Model: $MODEL"
echo "  Epochs: $EPOCHS"
echo "  Batch size: $BATCH"
echo "  Device: $DEVICE"
echo "  Experiment name: $EXP_NAME"
echo ""

# 检测是否使用多卡
if [[ $DEVICE == *","* ]]; then
    echo "🚀 Multi-GPU training enabled"
    GPU_COUNT=$(echo $DEVICE | tr ',' '\n' | wc -l)
    echo "   GPUs: $DEVICE ($GPU_COUNT cards)"
    echo "   Effective batch size: $BATCH per GPU, total $(($BATCH * $GPU_COUNT))"
else
    echo "🚀 Single GPU training"
    echo "   GPU: $DEVICE"
fi
echo ""

# 检查数据
if [ ! -f "../data/dataset.yaml" ]; then
    echo "📋 Preparing dataset first..."
    python prepare_data.py
fi

# 后台训练
nohup python -u train.py \
    --model $MODEL \
    --epochs $EPOCHS \
    --batch $BATCH \
    --img 640 \
    --device $DEVICE \
    --workers 8 \
    --project runs/train \
    --name $EXP_NAME \
    --cache \
    > yolo_train2.log 2>&1 &

PID=$!
echo "✅ Training started in background"
echo "   PID: $PID"
echo "   Experiment: $EXP_NAME"
echo "   Weights will be saved to: runs/train/$EXP_NAME/weights/"
echo "   Log: yolo_train.log"
echo ""
echo "💡 Monitor training:"
echo "   tail -f yolo_train.log"
echo ""
echo "💡 Stop training:"
echo "   kill $PID"
echo ""
