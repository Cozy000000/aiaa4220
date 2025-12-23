#!/bin/bash
# YOLOv12 注意力增强 - 完整示例命令集合
# 包含从验证到训练到对比的所有步骤

echo "=========================================================================="
echo "  YOLOv12 注意力增强 - 完整工作流程示例"
echo "=========================================================================="
echo ""
echo "请选择要执行的步骤（或按顺序执行全部）："
echo ""
echo "  1. 验证环境和模块"
echo "  2. 测试注意力模块性能"
echo "  3. 训练轻量增强版"
echo "  4. 训练 CBAM 增强版"
echo "  5. 训练基线对比（原始 YOLOv12m）"
echo "  6. 对比所有结果"
echo "  7. 查看快速参考"
echo "  8. 查看完整指南"
echo "  0. 执行完整流程（步骤 1-6）"
echo ""
read -p "请输入选项 [0-8]: " choice

case $choice in
    1)
        echo ""
        echo "=========================================="
        echo "  Step 1: 验证环境和模块"
        echo "=========================================="
        echo ""
        bash verify_attention_setup.sh
        ;;
    
    2)
        echo ""
        echo "=========================================="
        echo "  Step 2: 测试注意力模块性能"
        echo "=========================================="
        echo ""
        python3 attention_modules.py
        ;;
    
    3)
        echo ""
        echo "=========================================="
        echo "  Step 3: 训练轻量增强版"
        echo "=========================================="
        echo ""
        read -p "GPU 设备 [默认: 0]: " device
        device=${device:-0}
        read -p "批大小 [默认: 16]: " batch
        batch=${batch:-16}
        read -p "训练轮数 [默认: 150]: " epochs
        epochs=${epochs:-150}
        
        echo ""
        echo "启动训练："
        echo "  配置: yolo12m_attention.yaml"
        echo "  设备: GPU $device"
        echo "  批大小: $batch"
        echo "  轮数: $epochs"
        echo ""
        
        bash quick_train_attention.sh light $device $batch $epochs
        
        echo ""
        echo "✅ 训练已在后台启动"
        echo "💡 监控: tail -f train_yolo12m_light_attention.log"
        ;;
    
    4)
        echo ""
        echo "=========================================="
        echo "  Step 4: 训练 CBAM 增强版"
        echo "=========================================="
        echo ""
        read -p "GPU 设备 [默认: 0]: " device
        device=${device:-0}
        read -p "批大小 [默认: 16]: " batch
        batch=${batch:-16}
        read -p "训练轮数 [默认: 150]: " epochs
        epochs=${epochs:-150}
        
        echo ""
        echo "启动训练："
        echo "  配置: yolo12m_cbam.yaml"
        echo "  设备: GPU $device"
        echo "  批大小: $batch"
        echo "  轮数: $epochs"
        echo ""
        
        bash quick_train_attention.sh cbam $device $batch $epochs
        
        echo ""
        echo "✅ 训练已在后台启动"
        echo "💡 监控: tail -f train_yolo12m_cbam.log"
        ;;
    
    5)
        echo ""
        echo "=========================================="
        echo "  Step 5: 训练基线对比"
        echo "=========================================="
        echo ""
        read -p "GPU 设备 [默认: 0]: " device
        device=${device:-0}
        read -p "批大小 [默认: 16]: " batch
        batch=${batch:-16}
        read -p "训练轮数 [默认: 150]: " epochs
        epochs=${epochs:-150}
        
        echo ""
        echo "启动基线训练："
        echo "  模型: yolov12m.pt"
        echo "  设备: GPU $device"
        echo "  批大小: $batch"
        echo "  轮数: $epochs"
        echo ""
        
        nohup python -u train.py \
            --model yolov12m.pt \
            --epochs $epochs \
            --batch $batch \
            --img 640 \
            --device $device \
            --workers 8 \
            --project runs/train \
            --name yolo12m_baseline \
            --cache \
            > train_baseline.log 2>&1 &
        
        PID=$!
        echo "✅ 基线训练已启动 (PID: $PID)"
        echo "💡 监控: tail -f train_baseline.log"
        ;;
    
    6)
        echo ""
        echo "=========================================="
        echo "  Step 6: 对比所有结果"
        echo "=========================================="
        echo ""
        
        # 查找所有训练结果
        RUNS=$(ls -d runs/train/*yolo12m* 2>/dev/null)
        
        if [ -z "$RUNS" ]; then
            echo "❌ 未找到训练结果"
            echo "请先完成至少一次训练（步骤 3-5）"
            exit 1
        fi
        
        echo "找到以下训练结果："
        echo "$RUNS" | nl
        echo ""
        
        read -p "是否继续对比？[y/N]: " confirm
        if [[ $confirm == [yY] ]]; then
            python3 compare_attention_results.py --runs $RUNS
            
            echo ""
            echo "✅ 对比完成"
            echo "📊 查看结果："
            echo "   - attention_comparison.png"
            echo "   - attention_comparison.pdf"
            echo "   - attention_comparison.csv"
        fi
        ;;
    
    7)
        echo ""
        python3 QUICK_REFERENCE.py
        ;;
    
    8)
        echo ""
        less ATTENTION_GUIDE.md
        ;;
    
    0)
        echo ""
        echo "=========================================================================="
        echo "  执行完整流程"
        echo "=========================================================================="
        echo ""
        
        # Step 1
        echo "📦 Step 1/6: 验证环境"
        bash verify_attention_setup.sh
        if [ $? -ne 0 ]; then
            echo "❌ 验证失败，请检查环境"
            exit 1
        fi
        
        # Step 2
        echo ""
        echo "🧪 Step 2/6: 测试模块"
        python3 attention_modules.py
        
        # 获取配置
        echo ""
        read -p "GPU 设备 [默认: 0]: " device
        device=${device:-0}
        read -p "批大小 [默认: 16]: " batch
        batch=${batch:-16}
        read -p "训练轮数 [默认: 100]: " epochs
        epochs=${epochs:-100}
        
        # Step 3
        echo ""
        echo "🚀 Step 3/6: 训练基线"
        nohup python -u train.py \
            --model yolov12m.pt \
            --epochs $epochs \
            --batch $batch \
            --device $device \
            --name yolo12m_baseline \
            --cache \
            > train_baseline.log 2>&1 &
        BASELINE_PID=$!
        echo "  ✓ 基线训练启动 (PID: $BASELINE_PID)"
        
        # Step 4
        echo ""
        echo "🚀 Step 4/6: 训练轻量增强版"
        bash quick_train_attention.sh light $device $batch $epochs
        echo "  ✓ 轻量版训练启动"
        
        # Step 5
        echo ""
        echo "🚀 Step 5/6: 训练 CBAM 版"
        bash quick_train_attention.sh cbam $device $batch $epochs
        echo "  ✓ CBAM 版训练启动"
        
        # 等待提示
        echo ""
        echo "=========================================================================="
        echo "  ✅ 所有训练已启动"
        echo "=========================================================================="
        echo ""
        echo "监控进度："
        echo "  - 基线:     tail -f train_baseline.log"
        echo "  - 轻量版:   tail -f train_yolo12m_light_attention.log"
        echo "  - CBAM版:   tail -f train_yolo12m_cbam.log"
        echo ""
        echo "训练完成后，运行以下命令对比结果："
        echo "  bash examples_workflow.sh 6"
        echo ""
        echo "或手动对比："
        echo "  python3 compare_attention_results.py \\"
        echo "    --runs runs/train/yolo12m_baseline \\"
        echo "           runs/train/yolo12m_light_* \\"
        echo "           runs/train/yolo12m_cbam_*"
        echo ""
        ;;
    
    *)
        echo ""
        echo "❌ 无效选项"
        exit 1
        ;;
esac

echo ""
echo "=========================================================================="
echo "  完成！"
echo "=========================================================================="
