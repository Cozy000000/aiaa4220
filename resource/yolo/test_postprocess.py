"""
在验证集上测试不同的后处理策略
找到最佳的阈值设置
"""
import pandas as pd
import json
import subprocess
import os

# 1. 先检查是否有验证集的预测结果
val_pred_file = '/home/czy/aiaa4220/resource/yolo/val_predictions.json'
val_gt_file = '/home/czy/aiaa4220/resource/data/val.json'

if not os.path.exists(val_pred_file):
    print(f"❌ 没有找到验证集预测文件: {val_pred_file}")
    print("需要先在验证集上运行模型得到预测结果")
    print("\n如果你有验证集预测，请确保文件路径正确")
    exit(1)

print("测试不同的后处理策略...")
print("=" * 80)

# 读取验证集预测
with open(val_pred_file) as f:
    val_preds = json.load(f)

print(f"验证集预测数: {len(val_preds)}")

# 测试策略1: 只过滤极低分
strategies = [
    ('baseline', 0.0, 'Baseline - 无过滤'),
    ('filter_0.01', 0.01, '过滤 < 0.01'),
    ('filter_0.02', 0.02, '过滤 < 0.02'),
    ('filter_0.05', 0.05, '过滤 < 0.05'),
    ('filter_0.1', 0.1, '过滤 < 0.1'),
]

for name, threshold, desc in strategies:
    # 应用过滤
    filtered = [p for p in val_preds if p['score'] >= threshold]
    
    # 保存临时文件
    temp_file = f'/tmp/val_pred_{name}.json'
    with open(temp_file, 'w') as f:
        json.dump(filtered, f)
    
    print(f"\n策略: {desc}")
    print(f"  保留检测数: {len(filtered)}/{len(val_preds)} ({len(filtered)/len(val_preds)*100:.1f}%)")
    
    # 评估
    cmd = f"python /home/czy/aiaa4220/resource/eval.py --gt {val_gt_file} --pred {temp_file}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    # 提取mAP
    for line in result.stdout.split('\n'):
        if 'Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]' in line:
            print(f"  {line}")
            
print("\n" + "=" * 80)
print("测试完成！选择mAP最高的策略")
