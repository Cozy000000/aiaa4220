"""
对比优化前后的训练效果
比较标准训练和空间注意力增强训练的性能差异
"""
import json
from pathlib import Path
import numpy as np
from collections import defaultdict

def analyze_results(weights_path, name="Model"):
    """分析训练结果"""
    weights_dir = Path(weights_path).parent.parent
    results_file = weights_dir / 'results.csv'
    
    if not results_file.exists():
        print(f"⚠️  Results file not found: {results_file}")
        return None
    
    # 读取results.csv
    import pandas as pd
    df = pd.read_csv(results_file)
    
    # 提取关键指标
    best_epoch = df['metrics/mAP50-95(B)'].idxmax()
    
    metrics = {
        'name': name,
        'best_epoch': best_epoch,
        'box_loss': df.loc[best_epoch, 'train/box_loss'],
        'cls_loss': df.loc[best_epoch, 'train/cls_loss'],
        'dfl_loss': df.loc[best_epoch, 'train/dfl_loss'],
        'mAP50': df.loc[best_epoch, 'metrics/mAP50(B)'],
        'mAP50-95': df.loc[best_epoch, 'metrics/mAP50-95(B)'],
        'precision': df.loc[best_epoch, 'metrics/precision(B)'],
        'recall': df.loc[best_epoch, 'metrics/recall(B)'],
    }
    
    return metrics


def compare_models(baseline_weights, enhanced_weights):
    """对比两个模型"""
    print("\n" + "="*80)
    print("  📊 Training Results Comparison")
    print("="*80 + "\n")
    
    baseline = analyze_results(baseline_weights, "Baseline (原始)")
    enhanced = analyze_results(enhanced_weights, "Enhanced (空间注意力)")
    
    if baseline is None or enhanced is None:
        print("❌ Cannot compare - missing results")
        return
    
    # 打印对比表格
    print(f"{'指标':<20} {'原始训练':<15} {'空间注意力':<15} {'改进':<15}")
    print("-" * 80)
    
    metrics_to_compare = [
        ('Best Epoch', 'best_epoch', ''),
        ('Box Loss', 'box_loss', 'lower'),
        ('Class Loss', 'cls_loss', 'lower'),
        ('DFL Loss', 'dfl_loss', 'lower'),
        ('mAP@0.5', 'mAP50', 'higher'),
        ('mAP@0.5:0.95', 'mAP50-95', 'higher'),
        ('Precision', 'precision', 'higher'),
        ('Recall', 'recall', 'higher'),
    ]
    
    for name, key, direction in metrics_to_compare:
        base_val = baseline[key]
        enh_val = enhanced[key]
        
        if direction == '':
            print(f"{name:<20} {base_val:<15.0f} {enh_val:<15.0f} {'-':<15}")
        else:
            diff = enh_val - base_val
            diff_pct = (diff / base_val) * 100 if base_val != 0 else 0
            
            if direction == 'higher':
                symbol = '↑' if diff > 0 else '↓'
                color = '✅' if diff > 0 else '⚠️'
            else:
                symbol = '↓' if diff < 0 else '↑'
                color = '✅' if diff < 0 else '⚠️'
            
            print(f"{name:<20} {base_val:<15.4f} {enh_val:<15.4f} {color} {symbol}{abs(diff_pct):.2f}%")
    
    print("\n" + "="*80)
    
    # 关键改进总结
    map_improvement = (enhanced['mAP50-95'] - baseline['mAP50-95']) / baseline['mAP50-95'] * 100
    box_improvement = (baseline['box_loss'] - enhanced['box_loss']) / baseline['box_loss'] * 100
    
    print("\n🎯 关键改进:")
    print(f"  • mAP@0.5:0.95: {baseline['mAP50-95']:.4f} → {enhanced['mAP50-95']:.4f} ({map_improvement:+.2f}%)")
    print(f"  • Box Loss: {baseline['box_loss']:.4f} → {enhanced['box_loss']:.4f} ({box_improvement:+.2f}%)")
    
    if enhanced['mAP50-95'] > 0.87:
        print(f"\n🎉 成功达到目标！mAP@0.5:0.95 = {enhanced['mAP50-95']:.4f} > 0.87")
    else:
        gap = 0.87 - enhanced['mAP50-95']
        print(f"\n⚠️  距离目标还差 {gap:.4f} ({gap/0.87*100:.2f}%)")
        print("   建议:")
        print("   1. 增加训练轮数至300 epochs")
        print("   2. 进一步提高box权重至8.0-10.0")
        print("   3. 使用TTA推理增强")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=str, 
                        default='runs/train/yolo12x_baseline/weights/best.pt',
                        help='Baseline model weights')
    parser.add_argument('--enhanced', type=str,
                        default='runs/train/yolo12x_sota_v2/weights/best.pt',
                        help='Enhanced model weights')
    
    args = parser.parse_args()
    
    compare_models(args.baseline, args.enhanced)
