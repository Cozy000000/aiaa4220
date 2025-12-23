"""
完整的验证集后处理测试流程
"""
import subprocess
import json
import os
import pandas as pd

# 配置
MODEL_WEIGHT = "/home/czy/aiaa4220/resource/yolo/runs/train/exp/weights/best.pt"
DATA_YAML = "/home/czy/aiaa4220/resource/yolo/data.yaml"
VAL_GT = "/home/czy/aiaa4220/resource/data/val.json"

print("=" * 80)
print("验证集后处理测试")
print("=" * 80)

# 步骤1: 在验证集上运行预测（低阈值）
print("\n步骤1: 在验证集上运行预测...")
print(f"使用模型: {MODEL_WEIGHT}")

cmd = f"""
cd /home/czy/aiaa4220/resource/yolo && \
yolo val model={MODEL_WEIGHT} \
     data={DATA_YAML} \
     split=val \
     save_json=True \
     conf=0.001 \
     iou=0.7 \
     max_det=300
"""

print(f"运行命令: {cmd}")
result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

if result.returncode != 0:
    print(f"❌ 预测失败:")
    print(result.stderr)
    exit(1)

print("✓ 预测完成")

# 查找生成的predictions.json
pred_file = None
for root, dirs, files in os.walk("/home/czy/aiaa4220/resource/yolo/runs/detect"):
    if "predictions.json" in files:
        pred_file = os.path.join(root, "predictions.json")
        break

if not pred_file:
    print("❌ 没有找到predictions.json")
    exit(1)

print(f"预测文件: {pred_file}")

# 步骤2: 读取预测结果
with open(pred_file) as f:
    predictions = json.load(f)

print(f"预测数量: {len(predictions)}")

# 步骤3: 测试不同的后处理策略
strategies = {
    'baseline': lambda p: p['score'] >= 0.0,
    'filter_0.01': lambda p: p['score'] >= 0.01,
    'filter_0.02': lambda p: p['score'] >= 0.02,
    'filter_0.05': lambda p: p['score'] >= 0.05,
    'filter_0.1': lambda p: p['score'] >= 0.1,
    'safe_filter': lambda p: (
        p['score'] >= 0.02 and 
        not ((p['bbox'][0] < 0.5 or p['bbox'][1] < 0.5) and p['score'] < 0.3)
    ),
}

print("\n" + "=" * 80)
print("测试不同策略...")
print("=" * 80)

results = []

for name, filter_func in strategies.items():
    # 应用过滤
    filtered = [p for p in predictions if filter_func(p)]
    
    # 保存临时文件
    temp_file = f'/tmp/val_pred_{name}.json'
    with open(temp_file, 'w') as f:
        json.dump(filtered, f)
    
    # 评估
    eval_cmd = f"python /home/czy/aiaa4220/resource/eval.py --gt {VAL_GT} --pred {temp_file}"
    eval_result = subprocess.run(eval_cmd, shell=True, capture_output=True, text=True)
    
    # 提取mAP
    map_50_95 = None
    for line in eval_result.stdout.split('\n'):
        if 'Average Precision  (AP) @[ IoU=0.50:0.95' in line:
            parts = line.split('=')
            if len(parts) > 1:
                map_50_95 = float(parts[-1].strip())
    
    保留率 = len(filtered) / len(predictions) * 100
    
    results.append({
        'strategy': name,
        'kept': len(filtered),
        'total': len(predictions),
        'ratio': 保留率,
        'mAP': map_50_95 if map_50_95 else 0.0
    })
    
    print(f"\n{name}:")
    print(f"  保留: {len(filtered)}/{len(predictions)} ({保留率:.1f}%)")
    if map_50_95:
        print(f"  mAP@50-95: {map_50_95:.4f}")

# 找出最佳策略
print("\n" + "=" * 80)
print("结果汇总:")
print("=" * 80)
print(f"{'策略':<20} {'保留率':>10} {'mAP@50-95':>12}")
print("-" * 50)

best_strategy = None
best_map = 0.0

for r in results:
    print(f"{r['strategy']:<20} {r['ratio']:>9.1f}% {r['mAP']:>12.4f}")
    if r['mAP'] > best_map:
        best_map = r['mAP']
        best_strategy = r['strategy']

print("\n" + "=" * 80)
print(f"✓ 最佳策略: {best_strategy} (mAP={best_map:.4f})")
print("=" * 80)

print(f"\n现在可以用这个策略处理测试集了!")
