#!/bin/bash

# YOLOv12x SOTA训练完整示例
# 展示从训练到评估的完整流程

echo "============================================================"
echo "  📚 YOLOv12x SOTA Training - Complete Example"
echo "============================================================"
echo ""

# ==================== 第1步: 环境准备 ====================
echo "【第1步】准备环境..."
echo ""

# 激活conda环境（根据您的实际环境修改）
# source activate tokenskip

# 检查必要的包
echo "检查依赖包..."
python -c "import torch; print(f'✅ PyTorch {torch.__version__}')" || exit 1
python -c "import ultralytics; print(f'✅ Ultralytics {ultralytics.__version__}')" || exit 1
python -c "import numpy; print(f'✅ NumPy {numpy.__version__}')" || exit 1
python -c "import pandas; print(f'✅ Pandas {pandas.__version__}')" || exit 1

echo ""
echo "✅ 环境准备完成"
echo ""

# ==================== 第2步: 数据检查 ====================
echo "【第2步】检查数据集..."
echo ""

if [ -f "../data/dataset.yaml" ]; then
    echo "✅ dataset.yaml 存在"
    cat ../data/dataset.yaml
else
    echo "❌ dataset.yaml 不存在"
    exit 1
fi

echo ""
echo "检查数据集完整性..."
python check_data.py --data ../data/dataset.yaml

echo ""
echo "✅ 数据检查完成"
echo ""

# ==================== 第3步: 开始训练 ====================
echo "【第3步】开始训练（方法演示）..."
echo ""
echo "可选的训练方法："
echo ""

# 方法A: 使用一键脚本（推荐新手）
echo "方法A: 一键启动（最简单）"
echo "----------------------------------------"
echo "./run_sota_training.sh"
echo ""

# 方法B: 使用简化脚本
echo "方法B: 简化启动"
echo "----------------------------------------"
echo "./train_yolo12x_sota.sh"
echo ""

# 方法C: 完全自定义
echo "方法C: 完全自定义（推荐高级用户）"
echo "----------------------------------------"
cat << 'EOF'
python train_spatial_attention.py \
    --model yolov12x.pt \
    --data ../data/dataset.yaml \
    --epochs 250 \
    --batch 16 \
    --img 640 \
    --device 0 \
    --name yolo12x_sota_custom \
    --spatial-attention \
    --box-loss-weight 7.5 \
    --h-weight 1.5 \
    --workers 8 \
    --cache \
    --patience 50 \
    --save-period 50 \
    --optimizer auto \
    --lr0 0.01 \
    --lrf 0.01
EOF
echo ""

# 方法D: 多GPU训练
echo "方法D: 多GPU训练"
echo "----------------------------------------"
cat << 'EOF'
python train_spatial_attention.py \
    --model yolov12x.pt \
    --data ../data/dataset.yaml \
    --epochs 250 \
    --batch 32 \
    --device 0,1,2,3 \
    --name yolo12x_sota_multigpu \
    --spatial-attention \
    --box-loss-weight 7.5
EOF
echo ""

# 让用户选择
echo "请选择训练方法 (A/B/C/D) 或按 Enter 跳过训练演示："
read -r choice

case $choice in
    [Aa])
        echo "启动方法A..."
        ./run_sota_training.sh
        ;;
    [Bb])
        echo "启动方法B..."
        ./train_yolo12x_sota.sh
        ;;
    [Cc])
        echo "启动方法C..."
        python train_spatial_attention.py \
            --model yolov12x.pt \
            --data ../data/dataset.yaml \
            --epochs 250 \
            --batch 16 \
            --name yolo12x_sota_custom \
            --spatial-attention \
            --box-loss-weight 7.5
        ;;
    [Dd])
        echo "启动方法D..."
        echo "注意：确保您有多个GPU"
        python train_spatial_attention.py \
            --model yolov12x.pt \
            --data ../data/dataset.yaml \
            --epochs 250 \
            --batch 32 \
            --device 0,1 \
            --name yolo12x_sota_multigpu \
            --spatial-attention \
            --box-loss-weight 7.5
        ;;
    *)
        echo "跳过训练演示，继续后续步骤..."
        ;;
esac

echo ""

# ==================== 第4步: 监控训练（演示） ====================
echo "【第4步】监控训练..."
echo ""
echo "在另一个终端运行以下命令监控训练进度："
echo ""
echo "  python monitor_training.py --project yolo12x_sota_v2"
echo ""
echo "或者使用TensorBoard:"
echo ""
echo "  tensorboard --logdir runs/train/yolo12x_sota_v2"
echo ""

# ==================== 第5步: 训练后评估（演示） ====================
echo "【第5步】训练完成后的评估步骤..."
echo ""

# 假设训练已完成，模型位于:
WEIGHTS="runs/train/yolo12x_sota_v2/weights/best.pt"

echo "评估步骤A: 查看整体性能"
echo "----------------------------------------"
echo "python evaluate.py --weights $WEIGHTS"
echo ""

echo "评估步骤B: 分析定位误差"
echo "----------------------------------------"
echo "python test_postprocess_val.py --weights $WEIGHTS"
echo ""

echo "评估步骤C: 对比原始训练"
echo "----------------------------------------"
cat << 'EOF'
python compare_training_results.py \
    --baseline runs/train/yolo12x_baseline/weights/best.pt \
    --enhanced runs/train/yolo12x_sota_v2/weights/best.pt
EOF
echo ""

echo "评估步骤D: 可视化预测结果"
echo "----------------------------------------"
echo "python predict.py --weights $WEIGHTS --source ../data/images/val --save-txt"
echo ""

# ==================== 第6步: 生成提交文件（演示） ====================
echo "【第6步】生成测试集预测..."
echo ""
echo "python predict.py --weights $WEIGHTS --source ../data/images/test --save-json"
echo ""

# ==================== 第7步: 进一步优化（演示） ====================
echo "【第7步】如果需要进一步优化..."
echo ""

echo "优化方案A: 增加训练轮数"
echo "----------------------------------------"
cat << 'EOF'
python train_spatial_attention.py \
    --resume runs/train/yolo12x_sota_v2/weights/last.pt \
    --epochs 300
EOF
echo ""

echo "优化方案B: 调整box权重"
echo "----------------------------------------"
cat << 'EOF'
python train_spatial_attention.py \
    --model yolov12x.pt \
    --data ../data/dataset.yaml \
    --epochs 250 \
    --box-loss-weight 8.0 \
    --name yolo12x_sota_v3
EOF
echo ""

echo "优化方案C: 使用TTA推理"
echo "----------------------------------------"
echo "python predict.py --weights $WEIGHTS --augment"
echo ""

# ==================== 总结 ====================
echo ""
echo "============================================================"
echo "  ✅ 完整流程演示结束"
echo "============================================================"
echo ""
echo "📋 完整流程总结:"
echo ""
echo "  1. ✅ 环境检查"
echo "  2. ✅ 数据验证"
echo "  3. 🚀 训练模型（250 epochs）"
echo "  4. 📊 实时监控"
echo "  5. 🔍 评估性能"
echo "  6. 📦 生成预测"
echo "  7. 🎯 持续优化"
echo ""
echo "📚 相关文档:"
echo "  - QUICK_START.md         快速入门"
echo "  - SPATIAL_ATTENTION_README.md   技术细节"
echo "  - 训练日志: runs/train/yolo12x_sota_v2/"
echo ""
echo "💡 开始训练:"
echo "  ./run_sota_training.sh"
echo ""
echo "Good luck! 🎉"
echo ""
