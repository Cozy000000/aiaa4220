"""
在验证集上测试不同的后处理策略
需要先用最好的模型在验证集上做预测
"""
import os
import sys

print("=" * 80)
print("验证集后处理测试方案")
print("=" * 80)

# 检查是否有训练好的模型
models_dir = "/home/czy/aiaa4220/resource/yolo/runs/detect"
if not os.path.exists(models_dir):
    print("\n❌ 没有找到训练好的模型")
    print("需要先训练模型或使用已有的最好模型权重")
    sys.exit(1)

# 找最新的或最好的模型
model_dirs = []
if os.path.exists(models_dir):
    for d in os.listdir(models_dir):
        full_path = os.path.join(models_dir, d)
        if os.path.isdir(full_path):
            weights = os.path.join(full_path, "weights/best.pt")
            if os.path.exists(weights):
                model_dirs.append((d, weights, os.path.getmtime(weights)))

if model_dirs:
    # 按时间排序，最新的在前
    model_dirs.sort(key=lambda x: x[2], reverse=True)
    print(f"\n找到 {len(model_dirs)} 个训练好的模型:")
    for i, (name, weights, mtime) in enumerate(model_dirs[:5], 1):
        print(f"  {i}. {name}: {weights}")
    
    best_model = model_dirs[0][1]
    print(f"\n将使用最新模型: {best_model}")
else:
    print("\n❌ 没有找到可用的模型权重文件")
    print("请确保模型已训练完成")
    sys.exit(1)

print("\n" + "=" * 80)
print("执行步骤:")
print("=" * 80)
print("""
1. 在验证集上运行预测:
   cd /home/czy/aiaa4220/resource/yolo
   yolo val model={best_model} \\
        data=data.yaml \\
        split=val \\
        save_json=True \\
        conf=0.001  # 使用很低的阈值，保留所有检测
   
2. 预测结果会保存在: runs/detect/val/predictions.json

3. 然后运行测试脚本:
   python test_postprocess_on_val.py

这样就能知道哪种后处理策略最有效！
""".format(best_model=best_model))

print("=" * 80)
print("快捷命令:")
print("=" * 80)
print(f"""
# 1. 运行验证集预测
cd /home/czy/aiaa4220/resource/yolo
yolo val model={best_model} data=data.yaml split=val save_json=True conf=0.001

# 2. 测试后处理（预测完成后运行）
python test_postprocess_on_val.py
""".format(best_model=best_model))
