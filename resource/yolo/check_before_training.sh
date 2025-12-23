#!/bin/bash

# YOLOv12x SOTA训练 - 启动前检查清单

echo "╔═══════════════════════════════════════════════════════════╗"
echo "║                                                           ║"
echo "║       YOLOv12x SOTA训练 - 启动前检查清单                  ║"
echo "║                                                           ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo ""

CHECKS_PASSED=0
CHECKS_FAILED=0

# 检查1: Python环境
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查1: Python环境"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if command -v python &> /dev/null; then
    PYTHON_VERSION=$(python --version 2>&1)
    echo "  ✅ $PYTHON_VERSION"
    ((CHECKS_PASSED++))
else
    echo "  ❌ Python not found"
    ((CHECKS_FAILED++))
fi
echo ""

# 检查2: PyTorch
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查2: PyTorch"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if python -c "import torch; print(f'  ✅ PyTorch {torch.__version__}')" 2>/dev/null; then
    python -c "import torch; print(f'  ✅ CUDA Available: {torch.cuda.is_available()}')" 2>/dev/null
    if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        python -c "import torch; print(f'  ✅ GPU: {torch.cuda.get_device_name(0)}')" 2>/dev/null
        python -c "import torch; print(f'  ✅ CUDA Version: {torch.version.cuda}')" 2>/dev/null
    fi
    ((CHECKS_PASSED++))
else
    echo "  ❌ PyTorch not installed"
    ((CHECKS_FAILED++))
fi
echo ""

# 检查3: Ultralytics
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查3: Ultralytics"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if python -c "import ultralytics; print(f'  ✅ Ultralytics {ultralytics.__version__}')" 2>/dev/null; then
    ((CHECKS_PASSED++))
else
    echo "  ❌ Ultralytics not installed"
    echo "     Install: pip install ultralytics"
    ((CHECKS_FAILED++))
fi
echo ""

# 检查4: 数据集配置
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查4: 数据集配置"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ -f "../data/dataset.yaml" ]; then
    echo "  ✅ dataset.yaml 存在"
    ((CHECKS_PASSED++))
else
    echo "  ❌ dataset.yaml 不存在"
    echo "     路径: ../data/dataset.yaml"
    ((CHECKS_FAILED++))
fi
echo ""

# 检查5: 训练脚本
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查5: 训练脚本"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ -f "train_spatial_attention.py" ]; then
    echo "  ✅ train_spatial_attention.py"
    ((CHECKS_PASSED++))
else
    echo "  ❌ train_spatial_attention.py 不存在"
    ((CHECKS_FAILED++))
fi

if [ -x "run_sota_training.sh" ]; then
    echo "  ✅ run_sota_training.sh (可执行)"
else
    echo "  ⚠️  run_sota_training.sh (不可执行)"
    echo "     运行: chmod +x run_sota_training.sh"
fi

if [ -x "train_yolo12x_sota.sh" ]; then
    echo "  ✅ train_yolo12x_sota.sh (可执行)"
else
    echo "  ⚠️  train_yolo12x_sota.sh (不可执行)"
    echo "     运行: chmod +x train_yolo12x_sota.sh"
fi
echo ""

# 检查6: 辅助工具
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查6: 辅助工具"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
TOOLS=("monitor_training.py" "compare_training_results.py")
for tool in "${TOOLS[@]}"; do
    if [ -f "$tool" ]; then
        echo "  ✅ $tool"
    else
        echo "  ⚠️  $tool 不存在"
    fi
done
echo ""

# 检查7: 文档
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查7: 文档"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
DOCS=("README_INDEX.md" "QUICK_START.md" "TRAINING_SUMMARY.md")
for doc in "${DOCS[@]}"; do
    if [ -f "$doc" ]; then
        echo "  ✅ $doc"
    else
        echo "  ⚠️  $doc 不存在"
    fi
done
echo ""

# 检查8: 磁盘空间
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查8: 磁盘空间"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
AVAILABLE_SPACE=$(df -h . | awk 'NR==2 {print $4}')
echo "  ✅ 可用空间: $AVAILABLE_SPACE"
echo "     (建议: >50GB)"
echo ""

# 检查9: GPU显存
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✓ 检查9: GPU显存"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if command -v nvidia-smi &> /dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
    GPU_NAME=$(echo $GPU_INFO | cut -d',' -f1)
    GPU_MEM=$(echo $GPU_INFO | cut -d',' -f2)
    echo "  ✅ GPU: $GPU_NAME"
    echo "  ✅ 显存: ${GPU_MEM}MB"
    
    if [ "$GPU_MEM" -lt 12000 ]; then
        echo "  ⚠️  显存不足12GB，建议降低batch size"
    else
        echo "  ✅ 显存充足 (≥12GB)"
    fi
else
    echo "  ⚠️  nvidia-smi 不可用"
fi
echo ""

# 总结
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║                      检查总结                              ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo ""
echo "  通过: $CHECKS_PASSED"
echo "  失败: $CHECKS_FAILED"
echo ""

if [ $CHECKS_FAILED -eq 0 ]; then
    echo "✅ 所有关键检查通过！可以开始训练。"
    echo ""
    echo "╔═══════════════════════════════════════════════════════════╗"
    echo "║                    下一步操作                              ║"
    echo "╚═══════════════════════════════════════════════════════════╝"
    echo ""
    echo "选择一种方式开始训练："
    echo ""
    echo "【方法1】一键启动（推荐）"
    echo "  ./run_sota_training.sh"
    echo ""
    echo "【方法2】简化启动"
    echo "  ./train_yolo12x_sota.sh"
    echo ""
    echo "【方法3】自定义启动"
    echo "  python train_spatial_attention.py --model yolov12x.pt --box-loss-weight 7.5"
    echo ""
    echo "【查看文档】"
    echo "  cat README_INDEX.md"
    echo "  cat QUICK_START.md"
    echo ""
else
    echo "⚠️  有 $CHECKS_FAILED 项检查失败，请先解决这些问题。"
    echo ""
fi

echo "╔═══════════════════════════════════════════════════════════╗"
echo "║                     训练参数总览                           ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo ""
echo "  模型:          YOLOv12x"
echo "  训练轮数:      250 epochs"
echo "  Batch size:    16"
echo "  图像大小:      640x640"
echo ""
echo "  关键改进:"
echo "    • Box权重:     5.0 → 7.5 (+50%)"
echo "    • Close mosaic: 最后10 epochs"
echo "    • 高度权重:     1.5x"
echo ""
echo "  目标:"
echo "    • mAP@0.5:0.95:  0.87 → 0.88+"
echo "    • 高度偏差:      +2.42px → <1.5px"
echo "    • 大型物体误差:  <5.0px"
echo ""
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║                                                           ║"
echo "║                   🚀 Good Luck! 🎯                        ║"
echo "║                                                           ║"
echo "╚═══════════════════════════════════════════════════════════╝"
