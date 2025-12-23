#!/bin/bash
# 模型集成预测脚本：使用多个权重进行集成预测并转换为Kaggle格式
# 用法: bash ensemble_predict_and_convert.sh [conf] [device] [fusion_iou]

set -e  # 出错时停止

# 默认参数
CONF=${1:-0.25}
DEVICE=${2:-0}
FUSION_IOU=${3:-0.5}

# 权重文件路径 - 7个模型（多样化选择）
WEIGHT1="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
WEIGHT2="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
WEIGHT3="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
WEIGHT4="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b128_e200_20251118_214423/weights/best.pt"
WEIGHT5="/home/czy/aiaa4220/resource/yolo/runs/train/huang/best.pt"
WEIGHT6="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/best.pt"
WEIGHT7="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
WEIGHT8="/home/czy/aiaa4220/resource/yolo/runs/train/huang/last.pt"
WEIGHT9="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
WEIGHT10="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2a/weights/best.pt"
WEIGHT11="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2/weights/epoch200.pt"
WEIGHT12="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2/weights/best.pt"
WEIGHT13="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
WEIGHT14="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2a/weights/epoch200.pt"
WEIGHT15="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt"
WEIGHT16="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch300.pt"
WEIGHT17="/home/czy/aiaa4220/resource/yolo/runs/train/yolo12x_sota_v2a/weights/epoch200.pt"


#WEIGHT7="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch350.pt"

echo "======================================================================"
echo "  🔥 YOLO Ensemble Prediction Pipeline (7 Models) 🔥"
echo "======================================================================"
echo ""
echo "  Models:"
echo "    1. YOLOv12x b64 e400 - best"
echo "       $WEIGHT1"
echo "    2. YOLOv12x b64 e400 - epoch250"
echo "       $WEIGHT2"
echo "    3. YOLOv12x b64 e400 - epoch300"
echo "       $WEIGHT3"
echo "    4. YOLOv12x b128 e200 - best"
echo "       $WEIGHT4"
echo "    5. YOLOv12x b128 e200 - epoch190"
echo "       $WEIGHT5"
echo "    6. YOLOv12x b128 e500 - best"
echo "       $WEIGHT6"
echo "    7. YOLOv12l b128 e50 - best"
echo "       $WEIGHT7"
echo ""
echo "  Confidence: $CONF"
echo "  Device: $DEVICE"
echo "  Fusion IoU: $FUSION_IOU"
echo ""

# 检查权重文件
echo "🔍 Checking weight files..."
MISSING=0
for i in {1..15}; do
    weight_var="WEIGHT$i"
    weight="${!weight_var}"
    if [ ! -f "$weight" ]; then
        echo "  ❌ Model $i: NOT FOUND - $weight"
        MISSING=$((MISSING + 1))
    else
        size=$(du -h "$weight" | cut -f1)
        echo "  ✅ Model $i: OK ($size)"
    fi
done

if [ $MISSING -gt 0 ]; then
    echo ""
    echo "❌ Error: $MISSING weight file(s) not found!"
    exit 1
fi

echo ""

# Step 1: 运行集成预测
echo "🚀 Step 1/2: Running ensemble prediction with 7 models..."
echo "  This may take several minutes..."
echo ""

python ensemble_predict.py \
    --weights "$WEIGHT1" "$WEIGHT2" "$WEIGHT3" "$WEIGHT4" "$WEIGHT5" "$WEIGHT6" "$WEIGHT7" "$WEIGHT8" "$WEIGHT9" "$WEIGHT10" "$WEIGHT11" "$WEIGHT12" "$WEIGHT13" "$WEIGHT14" "$WEIGHT15" "$WEIGHT16" "$WEIGHT17" \
    --source ../data/images/test \
    --conf "$CONF" \
    --device "$DEVICE" \
    --fusion-iou "$FUSION_IOU" \
    --output test.bbox.ensemble_17models.json
# Step 2: 转换为Kaggle格式
echo ""
echo "🔄 Step 2/2: Converting to Kaggle CSV format..."
cd ../mm/work_dirs/faster-rcnn_r50_fpn_giou_20e/
python transfer.py \
    --pred "$(realpath ../../../yolo/test.bbox.ensemble_17models.json)" \
    --output "$(realpath ../../../yolo/submission_ensemble_17models.csv)"

cd - > /dev/null

echo ""
echo "======================================================================"
echo "  ✅ Ensemble Pipeline Complete!"
echo "======================================================================"
echo ""
echo "📄 Generated files:"
echo "  1. test.bbox.ensemble_7models.json  - Ensemble predictions (MM format)"
echo "  2. submission_ensemble_7models.csv  - Kaggle submission file"
echo ""
echo "💡 Ready to submit:"
echo "   Upload submission_ensemble_7models.csv to Kaggle"
echo ""
echo "📊 Ensemble strategy:"
echo "   - Used 7 model weights for voting"
echo "   - Models from different training configurations:"
echo "     • YOLOv12x trained with batch 64/128"
echo "     • Checkpoints from epochs 50-400"
echo "     • Mix of best and intermediate checkpoints"
echo "     • 1 YOLOv12l for diversity"
echo "   - Applied Weighted Box Fusion (WBF)"
echo "   - Fusion IoU threshold: $FUSION_IOU"
echo ""
