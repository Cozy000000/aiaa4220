#!/usr/bin/env python3
"""
快速验证数据准备是否正确
"""
from pathlib import Path
import yaml

def check_data():
    print("\n" + "="*60)
    print("  数据验证检查")
    print("="*60 + "\n")
    
    data_root = Path('../data')
    
    # 1. 检查dataset.yaml
    yaml_file = data_root / 'dataset.yaml'
    if yaml_file.exists():
        print("✅ dataset.yaml 存在")
        with open(yaml_file) as f:
            config = yaml.safe_load(f)
            print(f"   Classes: {len(config['names'])}")
    else:
        print("❌ dataset.yaml 不存在")
        return
    
    # 2. 检查图片
    splits = ['train', 'val', 'test']
    for split in splits:
        img_dir = data_root / 'images' / split
        if img_dir.exists():
            img_count = len(list(img_dir.glob('*.jpg')))
            print(f"✅ {split} 图片: {img_count}")
        else:
            print(f"❌ {split} 图片目录不存在")
    
    # 3. 检查标签
    for split in ['train', 'val']:
        label_dir = data_root / 'labels' / split
        if label_dir.exists():
            label_count = len(list(label_dir.glob('*.txt')))
            print(f"✅ {split} 标签: {label_count}")
        else:
            print(f"❌ {split} 标签目录不存在")
    
    # 4. 检查标签格式
    print("\n" + "="*60)
    print("  标签格式检查（随机抽样）")
    print("="*60 + "\n")
    
    train_labels = list((data_root / 'labels' / 'train').glob('*.txt'))
    if train_labels:
        sample_label = train_labels[0]
        with open(sample_label) as f:
            lines = f.readlines()[:3]
            print(f"文件: {sample_label.name}")
            print(f"标注数: {len(lines)}")
            print("示例标注:")
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls, x, y, w, h = parts
                    print(f"  类别: {cls}, bbox: [{x[:6]}, {y[:6]}, {w[:6]}, {h[:6]}]")
                    # 验证值在0-1之间
                    if all(0 <= float(v) <= 1 for v in [x, y, w, h]):
                        print(f"    ✅ 坐标归一化正确")
                    else:
                        print(f"    ❌ 坐标超出范围 [0, 1]")
    
    print("\n" + "="*60)
    print("  ✅ 数据验证完成！")
    print("="*60)
    print("\n准备开始训练：")
    print("  bash quick_train.sh")
    print("  或")
    print("  python train.py --model yolov11m.pt --epochs 100\n")

if __name__ == '__main__':
    check_data()
