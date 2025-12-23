#!/bin/bash
# 🎯 配置示例文件 - 复制此内容到 enhanced_predict_and_convert.sh 的配置区域

# ========== 示例配置 1: 单模型（最简单）==========
WEIGHTS=(
    "runs/detect/yolov12l_b64_e50_20251118_170721/weights/best.pt"
)

# ========== 示例配置 2: 双模型（推荐）==========
WEIGHTS=(
    "runs/detect/yolov12_train1/weights/best.pt"
    "runs/detect/yolov12_train2/weights/best.pt"
)

# ========== 示例配置 3: 三模型（高性能）==========
WEIGHTS=(
    "runs/detect/yolov12_train1/weights/best.pt"
    "runs/detect/yolov12_train2/weights/best.pt"
    "runs/detect/yolov12_train3/weights/best.pt"
)

# ========== 示例配置 4: 多epoch模型（集成不同epoch）==========
WEIGHTS=(
    "runs/detect/yolov12_main/weights/best.pt"
    "runs/detect/yolov12_main/weights/epoch_150.pt"
    "runs/detect/yolov12_main/weights/epoch_190.pt"
)

# ========== 示例配置 5: 混合模型（不同大小）==========
WEIGHTS=(
    "runs/detect/yolov12l/weights/best.pt"
    "runs/detect/yolov12m/weights/best.pt"
    "runs/detect/yolov12s/weights/best.pt"
)

# ========== 其他配置选项 ==========

# 测试图片路径
SOURCE="../data/images/test"
# 如果路径不同，修改为：
# SOURCE="/home/czy/aiaa4220/resource/data/images/test"

# GPU设备
DEVICE="0"
# 如果要使用其他GPU：
# DEVICE="1"  # 使用GPU 1
# DEVICE="0,1"  # 使用多GPU（暂不支持）

# 输出文件
JSON_OUTPUT="test.bbox.enhanced.json"
CSV_OUTPUT="submission_enhanced.csv"
# 可以修改为：
# CSV_OUTPUT="submission_v1.csv"
# CSV_OUTPUT="submission_final.csv"

# 转换脚本路径（一般不需要修改）
TRANSFER_SCRIPT="../mm/work_dirs/faster-rcnn_r50_fpn_giou_20e/transfer.py"
TEST_JSON="../data/test.json"

# ========== 高级参数调优（在对应模式下修改）==========

# 模式2配置（推荐提交）
# 在 enhanced_predict_and_convert.sh 第40-47行修改：
case $MODE in
    ...
    2)
        MODE_NAME="推荐提交模式（默认）"
        TTA_SCALES="640 800 1024"          # 可改为 "640 800" 加快速度
        TTA_FLIP="--tta-flip"              # 可删除此行关闭翻转
        TTA_BRIGHTNESS=""                   # 可改为 "--tta-brightness" 启用
        TTA_ROTATE=""                       # 可改为 "--tta-rotate" 启用
        CONF=0.20                          # 可改为 0.15-0.30
        FUSION_IOU=0.5                     # 可改为 0.4-0.6
        MAX_DET=300                        # 可改为 200-500
        ;;
    ...
esac

# ========== 使用方法 ==========

# 1. 从上面选择一个配置示例
# 2. 复制WEIGHTS部分
# 3. 粘贴到 enhanced_predict_and_convert.sh 的第18-21行
# 4. 根据实际路径修改
# 5. 运行: bash submit.sh
