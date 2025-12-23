#!/bin/bash
# 运行融合IoU阈值的贝叶斯优化
# 用法: bash run_fusion_iou_optimization.sh [n_trials]

set -e

N_TRIALS=${1:-20}  # 默认20次试验
DEVICE=${2:-4}     # 默认GPU 4

echo "======================================================================"
echo "  🔍 Bayesian Optimization - Fusion IoU Search"
echo "======================================================================"
echo ""
echo "  Parameters:"
echo "    Number of trials: $N_TRIALS"
echo "    Device: GPU $DEVICE"
echo "    Search range: fusion_iou ∈ [0.45, 0.75]"
echo ""
echo "  Fixed parameters (from previous optimization):"
echo "    conf = 0.08"
echo "    iou = 0.78"
echo "    box_conf = 0.35"
echo "    bottle_conf = 0.35"
echo ""
echo "  This will:"
echo "    1. Test different fusion_iou values on validation set"
echo "    2. Use 15-model ensemble with WBF"
echo "    3. Find optimal fusion_iou for best mAP"
echo ""
echo "  Expected time: ~${N_TRIALS} × 2-3 minutes = $((N_TRIALS * 2))-$((N_TRIALS * 3)) minutes"
echo ""
read -p "Press Enter to start optimization (or Ctrl+C to cancel)..."
echo ""

# 创建输出目录
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="fusion_iou_search_${TIMESTAMP}"

# 运行优化
python bayesian_optimize_fusion_iou.py \
    --n-trials $N_TRIALS \
    --study-name "fusion_iou_opt_${TIMESTAMP}" \
    --output-dir "$OUTPUT_DIR"

echo ""
echo "======================================================================"
echo "  ✅ Optimization Complete!"
echo "======================================================================"
echo ""
echo "  Results saved to: $OUTPUT_DIR"
echo ""
echo "  Files:"
echo "    - best_params.json          : Best parameters"
echo "    - trials.csv                : All trial results"
echo "    - optimization_history.png  : Optimization progress"
echo "    - fusion_iou_optimization.png : Fusion IoU analysis"
echo ""
echo "  Next steps:"
echo "    1. Check best_params.json for optimal fusion_iou"
echo "    2. Update ensemble_optimized.sh with best fusion_iou"
echo "    3. Run final ensemble prediction on test set"
echo ""
