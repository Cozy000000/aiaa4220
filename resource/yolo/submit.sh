#!/bin/bash
# 🎯 一键提交脚本 - 最简单的使用方式
# 用法：
#   bash submit.sh           # 使用默认配置（推荐模式）
#   bash submit.sh 1         # 快速验证模式
#   bash submit.sh 2         # 推荐提交模式（默认）
#   bash submit.sh 3         # 极限性能模式

MODE=${1:-2}

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║     🚀 一键生成Kaggle提交文件（增强版）                   ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# 显示模式
case $MODE in
    1)
        echo "📌 模式：快速验证（双尺度TTA，~1min/100图）"
        ;;
    2)
        echo "📌 模式：推荐提交（三尺度+翻转，~2min/100图）⭐"
        ;;
    3)
        echo "📌 模式：极限性能（完整TTA，~5min/100图）"
        ;;
esac

echo ""
echo "⚠️  请确保已在脚本中配置好模型权重路径！"
echo ""
read -p "按 Enter 继续，或 Ctrl+C 取消... " -r
echo ""

# 调用主脚本
bash enhanced_predict_and_convert.sh $MODE

# 检查是否成功
if [ $? -eq 0 ]; then
    echo ""
    echo "╔════════════════════════════════════════════════════════════╗"
    echo "║                    🎉 Success!                             ║"
    echo "╚════════════════════════════════════════════════════════════╝"
    echo ""
    echo "📤 下一步："
    echo "  1. 打开 Kaggle 竞赛提交页面"
    echo "  2. 上传 submission_enhanced.csv"
    echo "  3. 等待评分结果"
    echo ""
    echo "🔍 可选检查："
    echo "  查看前5行: head -n 5 submission_enhanced.csv"
    echo "  统计行数:   wc -l submission_enhanced.csv"
    echo ""
else
    echo ""
    echo "❌ 出错了！请检查上面的错误信息。"
    echo ""
fi
