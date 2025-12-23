#!/bin/bash
# 在验证集上测试后处理策略
# 使用指定的权重预测验证集，然后测试不同的score阈值

set -e

WEIGHTS="/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt"
DEVICE=0

echo "======================================================================"
echo "  验证集后处理测试"
echo "======================================================================"
echo ""
echo "  权重: $WEIGHTS"
echo "  设备: $DEVICE"
echo ""

# Step 1: 在验证集上预测（使用很低的阈值保留所有检测）
echo "🚀 Step 1: 在验证集上运行预测（conf=0.001 保留所有检测）..."
yolo predict \
    model="$WEIGHTS" \
    source=../data/images/val \
    conf=0.001 \
    iou=0.7 \
    save_json=True \
    save=False \
    device="$DEVICE" \
    project=runs/val_test \
    name=postprocess_test

# 找到生成的predictions.json
PRED_FILE=$(find runs/val_test/postprocess_test -name "predictions.json" | head -1)
if [ -z "$PRED_FILE" ]; then
    echo "❌ 预测文件未找到"
    exit 1
fi
echo "找到预测文件: $PRED_FILE"
cp "$PRED_FILE" val_predictions_raw.json

echo ""
echo "✅ 预测完成！生成文件: val_predictions_raw.json"
echo ""

# Step 2: 测试不同的后处理策略
echo "🔍 Step 2: 测试不同的后处理策略..."
python << 'PYTHON_SCRIPT'
import json
import subprocess

# 读取原始预测
with open('val_predictions_raw.json') as f:
    predictions = json.load(f)

print(f"原始预测数量: {len(predictions)}")

# 定义不同的过滤策略
strategies = [
    ('baseline', 0.0, '不过滤'),
    ('filter_0.001', 0.001, '过滤 < 0.001'),
    ('filter_0.01', 0.01, '过滤 < 0.01'),
    ('filter_0.02', 0.02, '过滤 < 0.02'),
    ('filter_0.05', 0.05, '过滤 < 0.05'),
    ('filter_0.1', 0.1, '过滤 < 0.1'),
    ('filter_0.2', 0.2, '过滤 < 0.2'),
]

print("\n" + "=" * 80)
print("测试不同的score阈值...")
print("=" * 80)

results = []

for name, threshold, desc in strategies:
    # 过滤
    filtered = [p for p in predictions if p['score'] >= threshold]
    
    # 保存
    temp_file = f'/tmp/val_{name}.json'
    with open(temp_file, 'w') as f:
        json.dump(filtered, f)
    
    # 评估
    cmd = f"python ../eval.py --gt ../data/val.json --pred {temp_file}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    # 提取mAP
    map_value = None
    for line in result.stdout.split('\n'):
        if 'Average Precision  (AP) @[ IoU=0.50:0.95' in line:
            parts = line.split('=')
            if len(parts) >= 2:
                try:
                    map_value = float(parts[-1].strip())
                except:
                    pass
    
    kept_ratio = len(filtered) / len(predictions) * 100
    
    print(f"\n{desc}:")
    print(f"  保留: {len(filtered)}/{len(predictions)} ({kept_ratio:.1f}%)")
    if map_value is not None:
        print(f"  mAP@0.5-0.95: {map_value:.4f}")
        results.append((name, threshold, kept_ratio, map_value))
    else:
        print(f"  mAP: 无法解析")

# 汇总结果
if results:
    print("\n" + "=" * 80)
    print("结果汇总:")
    print("=" * 80)
    print(f"{'策略':<20} {'阈值':>8} {'保留率':>10} {'mAP@50-95':>12}")
    print("-" * 60)
    
    best_map = 0
    best_strategy = None
    
    for name, threshold, ratio, map_val in results:
        print(f"{name:<20} {threshold:>8.3f} {ratio:>9.1f}% {map_val:>12.4f}")
        if map_val > best_map:
            best_map = map_val
            best_strategy = (name, threshold)
    
    print("\n" + "=" * 80)
    if best_strategy:
        print(f"✅ 最佳策略: {best_strategy[0]} (阈值={best_strategy[1]}, mAP={best_map:.4f})")
        print("=" * 80)
        print(f"\n💡 建议: 用阈值 {best_strategy[1]} 处理测试集")
    else:
        print("未找到最佳策略")
    print("=" * 80)

PYTHON_SCRIPT

echo ""
echo "======================================================================"
echo "  测试完成！"
echo "======================================================================"
