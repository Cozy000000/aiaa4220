#!/bin/bash
# YOLOv11 超参数优化启动脚本
# 支持单GPU和多GPU训练
# 
# 使用示例:
#   ./run_optimization.sh --device 0              # 使用GPU 0
#   ./run_optimization.sh --device 0,1            # 使用GPU 0和1
#   ./run_optimization.sh --device 0,1,2,3        # 使用GPU 0,1,2,3
#   ./run_optimization.sh --device 2,3 --batch 32 # 使用GPU 2和3，批次32

echo "=========================================="
echo "  YOLOv11 超参数优化"
echo "=========================================="

# 默认参数
MODEL="yolov11m.pt"
DATA="../data/dataset.yaml"
N_TRIALS=50
EPOCHS=50
BATCH=16
DEVICE="0"  # 默认使用GPU 0，可指定如: "0,1,2,3"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --trials)
            N_TRIALS="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch)
            BATCH="$2"
            shift 2
            ;;
        --help|-h)
            echo "使用方法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --device <gpu_ids>    指定GPU编号，如: 0 或 0,1,2,3 (默认: 0)"
            echo "  --model <model>       YOLO模型 (默认: yolov11m.pt)"
            echo "  --trials <n>          优化试验次数 (默认: 50)"
            echo "  --epochs <n>          每次训练轮数 (默认: 50)"
            echo "  --batch <n>           批次大小 (默认: 16)"
            echo "  --help, -h            显示此帮助信息"
            echo ""
            echo "示例:"
            echo "  $0 --device 0                    # 使用GPU 0"
            echo "  $0 --device 0,1                  # 使用GPU 0和1"
            echo "  $0 --device 2,3 --batch 32       # 使用GPU 2和3，批次32"
            echo "  $0 --device 0,1,2,3 --trials 100 # 使用4个GPU，100次试验"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            echo "使用 --help 查看帮助信息"
            exit 1
            ;;
    esac
done

# 检查GPU可用性
if [[ "$DEVICE" != "cpu" ]]; then
    IFS=',' read -ra GPU_ARRAY <<< "$DEVICE"
    echo ""
    echo "🔍 检查GPU可用性..."
    for gpu_id in "${GPU_ARRAY[@]}"; do
        if command -v nvidia-smi &> /dev/null; then
            if nvidia-smi -i "$gpu_id" &> /dev/null; then
                GPU_NAME=$(nvidia-smi -i "$gpu_id" --query-gpu=name --format=csv,noheader)
                echo "  ✅ GPU $gpu_id: $GPU_NAME"
            else
                echo "  ❌ GPU $gpu_id 不可用"
                exit 1
            fi
        fi
    done
fi

echo ""
echo "📋 配置信息:"
echo "  模型: $MODEL"
echo "  设备: GPU $DEVICE"
echo "  试验次数: $N_TRIALS"
echo "  每次训练轮数: $EPOCHS"
echo "  批次大小: $BATCH"
echo ""

# 安装依赖(如果需要)
echo "📦 检查依赖..."
if ! python -c "import skopt" 2>/dev/null; then
    echo "  安装 scikit-optimize..."
    pip install scikit-optimize -q
else
    echo "  ✅ scikit-optimize 已安装"
fi

echo ""
echo "🚀 开始超参数优化..."
echo "=========================================="
echo ""

# 运行优化
python hyperparameter_optimization.py \
    --model "$MODEL" \
    --data "$DATA" \
    --n-trials "$N_TRIALS" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --device "$DEVICE" \
    --workers 8 \
    --cache \
    --save-dir "runs/optimization_$(date +%Y%m%d_%H%M%S)"

echo ""
echo "=========================================="
echo "✅ 优化完成!"
echo "=========================================="
