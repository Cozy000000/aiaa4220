#!/bin/bash
# 自动化测试和评估脚本
# 用法: ./run_evaluation.sh [epoch_number]
# 例如: ./run_evaluation.sh 20

set -e  # 遇到错误立即退出

# 配置
EPOCH=${1:-20}  # 默认使用epoch 20，可以通过参数指定
CONFIG="config/faster-rcnn_r50_fpn_giou_20e.py"
WORK_DIR="work_dirs/faster-rcnn_r50_fpn_giou_20e"
CHECKPOINT="${WORK_DIR}/epoch_${EPOCH}.pth"
NUM_GPUS=4

echo "=========================================="
echo "目标检测模型评估脚本"
echo "=========================================="
echo "Epoch: ${EPOCH}"
echo "Checkpoint: ${CHECKPOINT}"
echo "GPUs: ${NUM_GPUS}"
echo "=========================================="
echo

# 检查checkpoint是否存在
if [ ! -f "${CHECKPOINT}" ]; then
    echo "❌ 错误: Checkpoint文件不存在: ${CHECKPOINT}"
    echo
    echo "可用的checkpoints:"
    ls -lh ${WORK_DIR}/*.pth 2>/dev/null || echo "  没有找到任何checkpoint文件"
    echo
    echo "提示: 可以使用其他epoch，例如:"
    echo "  ./run_evaluation.sh 1   # 使用epoch_1.pth"
    echo "  ./run_evaluation.sh 10  # 使用epoch_10.pth"
    exit 1
fi

echo "✓ Checkpoint文件存在"
echo

# 进入mm目录
cd mm

echo "=========================================="
echo "步骤1: 在测试集上生成预测"
echo "=========================================="
bash tools/dist_test.sh ${CONFIG} ${CHECKPOINT} ${NUM_GPUS}

if [ $? -eq 0 ]; then
    echo "✓ 测试完成"
else
    echo "❌ 测试失败"
    exit 1
fi
echo

# 检查输出文件
OUTPUT_FILE="${WORK_DIR}/test.bbox.json"
if [ ! -f "${OUTPUT_FILE}" ]; then
    echo "❌ 错误: 输出文件不存在: ${OUTPUT_FILE}"
    exit 1
fi

echo "✓ 预测文件已生成: ${OUTPUT_FILE}"
echo "  文件大小: $(du -h ${OUTPUT_FILE} | cut -f1)"
echo

# 返回上级目录进行评估
cd ..

echo "=========================================="
echo "步骤2: 评估结果（在验证集上）"
echo "=========================================="
python eval.py \
    --gt data/val.json \
    --pred mm/${OUTPUT_FILE} \
    --per-class

echo
echo "=========================================="
echo "✓ 评估完成！"
echo "=========================================="
echo "预测文件位置: mm/${OUTPUT_FILE}"
echo "可以将此文件用于提交"
echo "=========================================="
