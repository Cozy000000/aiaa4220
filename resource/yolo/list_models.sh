#!/bin/bash
# 列出所有训练的模型和权重

echo "======================================================================"
echo "  All Trained Models"
echo "======================================================================"
echo ""

if [ ! -d "runs/train" ]; then
    echo "❌ No training runs found"
    exit 0
fi

# 统计总数
TOTAL=$(find runs/train -name "best.pt" | wc -l)
echo "📊 Total trained models: $TOTAL"
echo ""

# 列出所有模型
echo "Models:"
echo "----------------------------------------------------------------------"
printf "%-40s %-15s %-10s\n" "Experiment Name" "Size (best.pt)" "Modified"
echo "----------------------------------------------------------------------"

for weights_dir in runs/train/*/weights; do
    if [ -f "$weights_dir/best.pt" ]; then
        exp_name=$(basename $(dirname $weights_dir))
        size=$(du -h "$weights_dir/best.pt" | cut -f1)
        modified=$(stat -c %y "$weights_dir/best.pt" | cut -d' ' -f1,2 | cut -d'.' -f1)
        printf "%-40s %-15s %-10s\n" "$exp_name" "$size" "$modified"
    fi
done

echo "----------------------------------------------------------------------"
echo ""
echo "💡 To use a specific model for prediction:"
echo "   python predict.py --weights runs/train/<experiment_name>/weights/best.pt"
echo ""
echo "💡 To compare models, check their results.png:"
echo "   ls runs/train/*/results.png"
echo ""
