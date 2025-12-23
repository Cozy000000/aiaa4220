"""
保守的后处理方案 - 基于ensemble特性

原理:
1. ensemble已经做了NMS，所以同一位置的低分检测很可能是误检
2. 但不能过滤太多，因为某些困难样本确实分数低
3. 只过滤"明显异常"的检测

策略: 多层过滤
- 过滤1: 极低分 (score < 0.02) - 这些几乎肯定是噪声
- 过滤2: 边缘检测 (x<0.5 or y<0.5) 且 score < 0.3 - 边缘误检
- 过滤3: 异常小框 (area < 50) 且 score < 0.5 - 太小的框不可靠
"""
import pandas as pd
import json

def safe_postprocess(predictions):
    """安全的后处理 - 只移除高置信度的噪声"""
    filtered = []
    
    for p in predictions:
        score = p['score']
        bbox = p['bbox']
        x, y, w, h = bbox
        area = w * h
        
        # 规则1: 过滤极低分 (< 0.02)
        if score < 0.02:
            continue
            
        # 规则2: 过滤边缘低分检测
        if (x < 0.5 or y < 0.5) and score < 0.3:
            continue
            
        # 规则3: 过滤异常小框
        if area < 50 and score < 0.5:
            continue
        
        filtered.append(p)
    
    return filtered

# 主程序
input_file = 'submission_ensemble_7models.csv'
output_file = 'submission_safe_filtered.csv'

print("应用保守后处理...")
df = pd.read_csv(input_file)

stats = {'total': 0, 'rule1': 0, 'rule2': 0, 'rule3': 0, 'kept': 0}

results = []
for idx, row in df.iterrows():
    preds = json.loads(row['predictions'])
    stats['total'] += len(preds)
    
    # 统计每个规则过滤的数量
    for p in preds:
        score = p['score']
        bbox = p['bbox']
        x, y, w, h = bbox
        area = w * h
        
        if score < 0.02:
            stats['rule1'] += 1
        elif (x < 0.5 or y < 0.5) and score < 0.3:
            stats['rule2'] += 1
        elif area < 50 and score < 0.5:
            stats['rule3'] += 1
        else:
            stats['kept'] += 1
    
    filtered = safe_postprocess(preds)
    results.append({
        'id': row['id'],
        'predictions': json.dumps(filtered)
    })

result_df = pd.DataFrame(results)
result_df.to_csv(output_file, index=False)

print("\n" + "=" * 80)
print("后处理完成!")
print("=" * 80)
print(f"\n原始检测数: {stats['total']}")
print(f"\n过滤统计:")
print(f"  规则1 (score < 0.02):           {stats['rule1']:5d} ({stats['rule1']/stats['total']*100:5.2f}%)")
print(f"  规则2 (边缘 & score < 0.3):     {stats['rule2']:5d} ({stats['rule2']/stats['total']*100:5.2f}%)")
print(f"  规则3 (小框 & score < 0.5):     {stats['rule3']:5d} ({stats['rule3']/stats['total']*100:5.2f}%)")
print(f"  保留:                            {stats['kept']:5d} ({stats['kept']/stats['total']*100:5.2f}%)")
print(f"\n保存到: {output_file}")
print(f"平均每图: {stats['total']/len(df):.2f} -> {stats['kept']/len(df):.2f}")
print("\n" + "=" * 80)
print("建议:")
print("1. 先提交这个文件测试效果")
print("2. 如果分数提升，说明后处理有效")
print("3. 如果分数下降，继续用原始文件 submission_ensemble_7models.csv")
print("=" * 80)
