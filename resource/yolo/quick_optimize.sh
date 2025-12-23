#!/bin/bash
# 快速启动超参数优化
# 用法: ./quick_optimize.sh <GPU编号>
#
# 示例:
#   ./quick_optimize.sh 0           # 使用GPU 0
#   ./quick_optimize.sh 0,1         # 使用GPU 0和1  
#   ./quick_optimize.sh 0,1,2,3     # 使用GPU 0,1,2,3
#   ./quick_optimize.sh 2,3         # 使用GPU 2和3

# 检查参数
if [ $# -eq 0 ]; then
    echo "请指定要使用的GPU编号！"
    echo ""
    echo "用法: $0 <GPU编号>"
    echo ""
    echo "示例:"
    echo "  $0 0           # 使用GPU 0"
    echo "  $0 0,1         # 使用GPU 0和1"
    echo "  $0 0,1,2,3     # 使用GPU 0,1,2,3"
    echo "  $0 2,3         # 使用GPU 2和3"
    echo ""
    exit 1
fi

GPUS=$1

# 显示GPU信息
echo "=========================================="
echo "  YOLOv12 超参数优化"
echo "=========================================="
echo ""
echo "🔍 检查GPU..."

IFS=',' read -ra GPU_ARRAY <<< "$GPUS"
for gpu_id in "${GPU_ARRAY[@]}"; do
    if command -v nvidia-smi &> /dev/null; then
        if nvidia-smi -i "$gpu_id" &> /dev/null; then
            GPU_NAME=$(nvidia-smi -i "$gpu_id" --query-gpu=name --format=csv,noheader)
            GPU_MEM=$(nvidia-smi -i "$gpu_id" --query-gpu=memory.total --format=csv,noheader)
            echo "  ✅ GPU $gpu_id: $GPU_NAME ($GPU_MEM)"
        else
            echo "  ❌ GPU $gpu_id 不可用"
            exit 1
        fi
    fi
done

# 根据GPU数量调整batch size
GPU_COUNT=${#GPU_ARRAY[@]}
if [ $GPU_COUNT -eq 1 ]; then
    BATCH=16
elif [ $GPU_COUNT -eq 2 ]; then
    BATCH=24
elif [ $GPU_COUNT -ge 3 ]; then
    BATCH=32
fi

echo ""
echo "📋 配置:"
echo "  GPU: $GPUS (${GPU_COUNT}张卡)"
echo "  Batch Size: $BATCH (自动调整)"
echo "  试验次数: 40"
echo "  每次训练: 30 epochs (默认warmup=3 epochs)"
echo "  模型保存: 否 (仅记录mAP)"
echo ""
echo "💡 说明:"
echo "  - 30 epochs是平衡速度和准确性的推荐值"
echo "  - YOLO默认前3个epoch为warmup (10%)"
echo "  - 每个trial不保存模型，节省磁盘空间"
echo ""
echo "🚀 开始优化..."
echo "=========================================="
echo ""

# 生成日志文件名
LOG_FILE="optimization_gpu${GPUS}_$(date +%Y%m%d_%H%M%S).log"

echo "📝 日志文件: $LOG_FILE"
echo ""

# 运行优化 (后台运行)
nohup python hyperparameter_optimization.py \
    --model yolov12x.pt \
    --data ../data/dataset.yaml \
    --n-trials 30 \
    --epochs 10 \
    --batch $BATCH \
    --device "$GPUS" \
    --workers $((GPU_COUNT * 4)) \
    --patience 10 \
    --cache \
    --save-dir "runs/optimization_gpu${GPUS}_$(date +%Y%m%d_%H%M%S)" > "$LOG_FILE" 2>&1 &

# 获取进程ID
PID=$!

echo "=========================================="
echo "✅ 优化已启动 (后台运行)"
echo "=========================================="
echo ""
echo "进程ID: $PID"
echo "日志文件: $LOG_FILE"
echo ""
echo "💡 使用以下命令:"
echo "  查看日志: tail -f $LOG_FILE"
echo "  查看进程: ps -p $PID"
echo "  停止优化: kill $PID"
echo ""
