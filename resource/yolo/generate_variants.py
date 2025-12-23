"""
测试3种不同强度的后处理方案
让你可以选择最合适的
"""
import pandas as pd
import json

def filter_v1_minimal(predictions):
    """最小过滤 - 只删除明显噪声"""
    return [p for p in predictions if p['score'] >= 0.01]

def filter_v2_safe(predictions):
    """安全过滤 - 多规则但保守"""
    filtered = []
    for p in predictions:
        score = p['score']
        bbox = p['bbox']
        x, y, w, h = bbox
        area = w * h
        
        # 过滤极低分
        if score < 0.02:
            continue
        # 过滤边缘低分
        if (x < 0.5 or y < 0.5) and score < 0.3:
            continue
        # 过滤小框低分
        if area < 50 and score < 0.5:
            continue
        
        filtered.append(p)
    return filtered

def filter_v3_moderate(predictions):
    """中等强度 - 基于分位数"""
    # 只保留 score > 某个阈值的检测
    # 但每张图至少保留top3
    sorted_preds = sorted(predictions, key=lambda x: x['score'], reverse=True)
    
    # 策略: 保留score>0.05 或者 top3
    filtered = []
    for i, p in enumerate(sorted_preds):
        if p['score'] >= 0.05 or i < 3:
            filtered.append(p)
    
    return filtered

# 主程序
input_file = 'submission_ensemble_7models.csv'
df = pd.read_csv(input_file)

strategies = [
    ('v1_minimal', filter_v1_minimal, '最小过滤(>=0.01)'),
    ('v2_safe', filter_v2_safe, '安全多规则'),
    ('v3_moderate', filter_v3_moderate, '中等强度(>=0.05或top3)'),
]

print("生成3个不同强度的后处理版本...\n")

for name, filter_func, desc in strategies:
    output_file = f'submission_{name}.csv'
    
    total_before = 0
    total_after = 0
    
    results = []
    for idx, row in df.iterrows():
        preds = json.loads(row['predictions'])
        total_before += len(preds)
        
        filtered = filter_func(preds)
        total_after += len(filtered)
        
        results.append({
            'id': row['id'],
            'predictions': json.dumps(filtered)
        })
    
    result_df = pd.DataFrame(results)
    result_df.to_csv(output_file, index=False)
    
    print(f"✓ {name}: {desc}")
    print(f"  文件: {output_file}")
    print(f"  检测数: {total_before} -> {total_after} (保留 {total_after/total_before*100:.1f}%)")
    print(f"  平均/图: {total_before/len(df):.2f} -> {total_after/len(df):.2f}")
    print()

print("=" * 80)
print("建议测试顺序:")
print("1. submission_v1_minimal.csv     - 最保守，最可能安全")
print("2. submission_v2_safe.csv        - 适中")
print("3. submission_v3_moderate.csv    - 较激进")
print("\n先测试v1，如果提升再试v2，依次类推")
print("如果都下降，说明后处理不适合，用原始文件")
print("=" * 80)
