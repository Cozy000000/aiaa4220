"""
保守的后处理 - 只做最安全的优化
只过滤明显的噪声，不修改bbox
"""
import pandas as pd
import json

input_file = 'submission_ensemble_7models.csv'
output_file = 'submission_filtered.csv'

print(f"读取: {input_file}")
df = pd.read_csv(input_file)

removed_count = 0
total_before = 0
total_after = 0

results = []

for idx, row in df.iterrows():
    image_id = row['id']
    predictions = json.loads(row['predictions'])
    total_before += len(predictions)
    
    # 只过滤极低分数（明显噪声）
    filtered = [p for p in predictions if p['score'] >= 0.05]  # 只移除 score < 0.05
    
    removed_count += len(predictions) - len(filtered)
    total_after += len(filtered)
    
    results.append({
        'id': image_id,
        'predictions': json.dumps(filtered)
    })

# 保存
result_df = pd.DataFrame(results)
result_df.to_csv(output_file, index=False)

print(f"\n完成!")
print(f"原始检测数: {total_before}")
print(f"移除检测数: {removed_count} ({removed_count/total_before*100:.1f}%)")
print(f"保留检测数: {total_after}")
print(f"平均每图: {total_before/len(df):.2f} -> {total_after/len(df):.2f}")
print(f"\n保存到: {output_file}")
