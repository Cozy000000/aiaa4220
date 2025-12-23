#!/bin/bash

# YOLOv12x SOTA 完整训练流程
# 一键启动训练和监控

echo "============================================================"
echo "  🚀 YOLOv12x SOTA Training Pipeline"
echo "  目标: mAP@0.5:0.95 > 0.87"
echo "============================================================"
echo ""

# 1. 检查环境
echo "1️⃣  检查训练环境..."
if ! command -v python &> /dev/null; then
    echo "❌ Python not found"
    exit 1
fi

if ! python -c "import torch" 2>/dev/null; then
    echo "❌ PyTorch not installed"
    exit 1
fi

if ! python -c "import ultralytics" 2>/dev/null; then
    echo "❌ Ultralytics not installed"
    echo "   Run: pip install ultralytics"
    exit 1
fi

echo "   ✅ Environment OK"
echo ""

# 2. 检查数据
echo "2️⃣  检查数据集..."
if [ ! -f "../data/dataset.yaml" ]; then
    echo "❌ dataset.yaml not found"
    exit 1
fi
echo "   ✅ Dataset OK"
echo ""

# 3. 启动训练监控（后台）
echo "3️⃣  启动训练监控..."
python monitor_training.py --project yolo12x_sota_v2 --interval 30 > monitor.log 2>&1 &
MONITOR_PID=$!
echo "   ✅ Monitor started (PID: $MONITOR_PID)"
echo "   View monitor: tail -f monitor.log"
echo ""

# 4. 开始训练
echo "4️⃣  开始训练..."
echo "============================================================"
echo ""

nohup python -u train_spatial_attention.py \
    --model yolov12x.pt \
    --data ../data/dataset.yaml \
    --epochs 260 \
    --batch 128 \
    --img 640 \
    --device 3,4,5,6 \
    --name yolo12x_sota_v2a \
    --spatial-attention \
    --box-loss-weight 9.5 \
    --h-weight 1.5 \
    --workers 8 \
    --optimizer AdamW \
    --lr0 0.001 \
    --lrf 0.01 \
    --weight-decay 0.01 \
    --cache \
    --patience 50 \
    --save-period 50 \
    > yolo12x_sota_v2_trainadam.log 2>&1 &

# 获取训练进程PID
TRAIN_PID=$!
echo "   ✅ Training started in background (PID: $TRAIN_PID)"
echo "   Log file: yolo12x_sota_v2_train.log"
echo ""

# 训练完成后的状态码
TRAIN_STATUS=0

# 5. 停止监控
echo ""
echo "5️⃣  训练和监控已在后台运行"
echo "============================================================"
echo ""
echo "📊 监控信息:"
echo "   训练PID: $TRAIN_PID"
echo "   监控PID: $MONITOR_PID"
echo ""
echo "📁 日志文件:"
echo "   训练日志: yolo12x_sota_v2_train.log"
echo "   监控日志: monitor.log"
echo ""
echo "💡 查看训练日志:"
echo "   tail -f yolo12x_sota_v2_train.log"
echo ""
echo "💡 查看监控:"
echo "   tail -f monitor.log"
echo ""
echo "💡 停止训练:"
echo "   kill $TRAIN_PID"
echo ""
echo "💡 停止监控:"
echo "   kill $MONITOR_PID"
echo ""
echo "💡 检查训练进程:"
echo "   ps aux | grep train_spatial_attention"
echo ""

# 6. 显示后续步骤
WEIGHTS_DIR="runs/train/yolo12x_sota_v2/weights"

echo "============================================================"
echo "  🎯 训练已启动！"
echo "============================================================"
echo ""
echo "📊 训练完成后的操作:"
echo ""
echo "  1. 评估模型:"
echo "     python evaluate.py --weights $WEIGHTS_DIR/best.pt"
echo ""
echo "  2. 测试定位精度:"
echo "     python test_postprocess_val.py --weights $WEIGHTS_DIR/best.pt"
echo ""
echo "  3. 对比原始训练:"
echo "     python compare_training_results.py \\"
echo "       --baseline runs/train/yolo12x_baseline/weights/best.pt \\"
echo "       --enhanced $WEIGHTS_DIR/best.pt"
echo ""
echo "  4. 生成预测:"
echo "     python predict.py --weights $WEIGHTS_DIR/best.pt"
echo ""
echo "============================================================"
echo ""
echo "🚀 Training is running in background! Good luck! 🎯"
echo ""
