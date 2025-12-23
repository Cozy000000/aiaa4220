#!/bin/bash
# 一键训练和预测脚本

set -e  # 遇到错误立即退出

echo "======================================================================"
echo "  YOLOv11 Complete Training and Prediction Pipeline"
echo "======================================================================"
echo ""

# 1. 检查环境
echo "📋 Step 1: Checking environment..."
if ! python -c "import ultralytics" 2>/dev/null; then
    echo "❌ ultralytics not installed"
    echo "Installing required packages..."
    pip install ultralytics opencv-python tqdm -q
fi
echo "✅ Environment ready"
echo ""

# 2. 准备数据
echo "📋 Step 2: Preparing dataset..."
if [ ! -f "../data/dataset.yaml" ]; then
    echo "Running data preparation..."
    python prepare_data.py
else
    echo "✅ Dataset already prepared"
fi
echo ""

# 3. 训练模型
echo "📋 Step 3: Training model..."
echo "Configuration:"
echo "  Model: yolov11m.pt"
echo "  Epochs: 100"
echo "  Batch size: 16"
echo "  Image size: 640"
echo ""
read -p "Start training? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python train.py \
        --model yolov11m.pt \
        --epochs 100 \
        --batch 16 \
        --img 640 \
        --device 0 \
        --workers 8 \
        --project runs/train \
        --name exp \
        --cache
    
    echo "✅ Training complete!"
else
    echo "⏭️  Skipping training"
fi
echo ""

# 4. 查找最佳权重
WEIGHTS="runs/train/exp/weights/best.pt"
if [ ! -f "$WEIGHTS" ]; then
    echo "⚠️  Best weights not found, looking for latest..."
    WEIGHTS=$(find runs/train -name "best.pt" -type f | head -1)
    if [ -z "$WEIGHTS" ]; then
        echo "❌ No trained weights found. Please train first."
        exit 1
    fi
fi
echo "🏆 Using weights: $WEIGHTS"
echo ""

# 5. 评估模型
echo "📋 Step 4: Evaluating model..."
python evaluate.py \
    --weights "$WEIGHTS" \
    --data ../data/dataset.yaml \
    --batch 16 \
    --img 640
echo ""

# 6. 预测测试集
echo "📋 Step 5: Predicting test set..."
python predict.py \
    --weights "$WEIGHTS" \
    --source ../data/images/test \
    --conf 0.25 \
    --iou 0.45 \
    --img 640 \
    --output submission.csv

echo ""
echo "======================================================================"
echo "  ✅ Pipeline Complete!"
echo "======================================================================"
echo ""
echo "📁 Output files:"
echo "  - Training results: runs/train/exp/"
echo "  - Evaluation results: runs/val/exp/"
echo "  - Submission file: submission.csv"
echo ""
echo "💡 Next steps:"
echo "  1. Check submission.csv"
echo "  2. Submit to Kaggle"
echo "  3. Celebrate! 🎉"
echo ""
