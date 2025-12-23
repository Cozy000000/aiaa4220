#!/bin/bash
# 继续训练脚本 - 从已有checkpoint恢复训练，使用nohup后台运行

CHECKPOINT=${1}  # 必填：checkpoint路径，如 runs/train/xxx/weights/epoch190.pt
ADDITIONAL_EPOCHS=${2:-100}  # 额外训练的轮数，默认100
BATCH=${3:-16}  # batch size
DEVICE=${4:-0}  # GPU设备，支持多卡如 "0,1,2,3"

# 参数检查
if [ -z "$CHECKPOINT" ]; then
    echo "❌ Error: Checkpoint path is required!"
    echo ""
    echo "Usage: bash resume_train.sh <checkpoint_path> [additional_epochs] [batch_size] [device]"
    echo ""
    echo "Example:"
    echo "  bash resume_train.sh runs/train/yolov12x_b128_e200_xxx/weights/epoch190.pt 200 64 \"5,6\""
    echo "  bash resume_train.sh runs/train/yolov12x_b128_e200_xxx/weights/last.pt 100 32 0"
    echo ""
    exit 1
fi

# 检查checkpoint文件是否存在
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Error: Checkpoint file not found: $CHECKPOINT"
    exit 1
fi

# 从checkpoint路径提取信息
CHECKPOINT_DIR=$(dirname $CHECKPOINT)
CHECKPOINT_FILE=$(basename $CHECKPOINT)
PARENT_DIR=$(dirname $CHECKPOINT_DIR)
PARENT_NAME=$(basename $PARENT_DIR)

# 提取已训练的epoch数（从文件名或路径）
if [[ $CHECKPOINT_FILE == epoch*.pt ]]; then
    TRAINED_EPOCHS=$(echo $CHECKPOINT_FILE | grep -oP 'epoch\K[0-9]+')
elif [[ $PARENT_NAME == *_e* ]]; then
    TRAINED_EPOCHS=$(echo $PARENT_NAME | grep -oP '_e\K[0-9]+')
else
    TRAINED_EPOCHS="unknown"
fi

# 计算总epoch数
if [ "$TRAINED_EPOCHS" != "unknown" ]; then
    TOTAL_EPOCHS=$((TRAINED_EPOCHS + ADDITIONAL_EPOCHS))
else
    TOTAL_EPOCHS=$ADDITIONAL_EPOCHS
fi

# 生成新的实验名称
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
if [ "$TRAINED_EPOCHS" != "unknown" ]; then
    EXP_NAME="resume_from_e${TRAINED_EPOCHS}_to_e${TOTAL_EPOCHS}_b${BATCH}_${TIMESTAMP}"
else
    EXP_NAME="resume_e${ADDITIONAL_EPOCHS}_b${BATCH}_${TIMESTAMP}"
fi

echo "======================================================================"
echo "  Resume YOLOv11/v12 Training from Checkpoint"
echo "======================================================================"
echo ""
echo "📌 Checkpoint Information:"
echo "  Checkpoint: $CHECKPOINT"
echo "  Already trained: $TRAINED_EPOCHS epochs"
echo ""
echo "⚙️  Training Configuration:"
echo "  Additional epochs: $ADDITIONAL_EPOCHS"
if [ "$TRAINED_EPOCHS" != "unknown" ]; then
echo "  Total epochs: $TOTAL_EPOCHS (from $TRAINED_EPOCHS to $TOTAL_EPOCHS)"
else
echo "  Total epochs: Will train $ADDITIONAL_EPOCHS more epochs"
fi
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

# 后台继续训练
# 注意：使用 --resume 参数从checkpoint恢复
nohup python -u resume_training.py \
    --checkpoint "$CHECKPOINT" \
    --epochs $TOTAL_EPOCHS \
    --batch $BATCH \
    --img 640 \
    --device $DEVICE \
    --workers 8 \
    --project runs/train \
    --name $EXP_NAME \
    --cache \
    > yolo_resume_train.log 2>&1 &

PID=$!
echo "✅ Resume training started in background"
echo "   PID: $PID"
echo "   From checkpoint: $CHECKPOINT"
if [ "$TRAINED_EPOCHS" != "unknown" ]; then
echo "   Resume from epoch: $TRAINED_EPOCHS"
echo "   Target epoch: $TOTAL_EPOCHS"
fi
echo "   Experiment: $EXP_NAME"
echo "   Weights will be saved to: runs/train/$EXP_NAME/weights/"
echo "   Log: yolo_resume_train.log"
echo ""
echo "💡 Monitor training:"
echo "   tail -f yolo_resume_train.log"
echo ""
echo "💡 Check progress:"
echo "   grep 'epoch' yolo_resume_train.log | tail -20"
echo ""
echo "💡 Stop training:"
echo "   kill $PID"
echo ""
