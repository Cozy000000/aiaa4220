#!/bin/bash
# 监控融合IoU优化进度

LOG_FILE="fusion_iou_optimization.log"

if [ ! -f "$LOG_FILE" ]; then
    echo "❌ Log file not found: $LOG_FILE"
    echo "Make sure the optimization is running."
    exit 1
fi

echo "======================================================================"
echo "  📊 Fusion IoU Optimization - Progress Monitor"
echo "======================================================================"
echo ""

# 显示最新的50行
echo "Latest output:"
echo "----------------------------------------------------------------------"
tail -n 50 "$LOG_FILE"
echo "----------------------------------------------------------------------"
echo ""

# 统计完成的trials
COMPLETED=$(grep -c "Trial.*Testing fusion_iou" "$LOG_FILE" || echo "0")
echo "Progress: $COMPLETED trials completed"
echo ""

# 检查是否完成
if grep -q "Optimization Complete!" "$LOG_FILE"; then
    echo "✅ Optimization finished!"
    echo ""
    echo "Best parameters:"
    grep -A 5 "Best Trial:" "$LOG_FILE" | head -n 6
    echo ""
    echo "Check results in: fusion_iou_search_results/"
else
    echo "⏳ Optimization still running..."
    echo ""
    echo "To monitor live:"
    echo "  tail -f $LOG_FILE"
    echo ""
    echo "To check if process is running:"
    echo "  ps aux | grep bayesian_optimize_fusion_iou"
fi
echo ""
