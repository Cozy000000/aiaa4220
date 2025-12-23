"""
可视化对比不同参数配置的效果
对比优化前后的检测结果
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict

def load_predictions(json_path):
    """加载预测结果"""
    with open(json_path, 'r') as f:
        return json.load(f)

def analyze_predictions(predictions):
    """分析预测结果"""
    stats = {
        'total': len(predictions),
        'images': len(set(p['image_id'] for p in predictions)),
        'avg_per_image': 0,
        'class_counts': defaultdict(int),
        'class_scores': defaultdict(list),
        'score_distribution': []
    }
    
    for pred in predictions:
        stats['class_counts'][pred['category_id']] += 1
        stats['class_scores'][pred['category_id']].append(pred['score'])
        stats['score_distribution'].append(pred['score'])
    
    stats['avg_per_image'] = stats['total'] / stats['images'] if stats['images'] > 0 else 0
    
    return stats

def plot_comparison(baseline_stats, optimized_stats, output_path='comparison.png'):
    """绘制对比图"""
    
    class_names = [
        'pillow', 'box', 'book', 'bottle', 'chair',
        'mug', 'door', 'shelf', 'plate', 'sofa'
    ]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Baseline vs Optimized Inference Comparison', fontsize=16, fontweight='bold')
    
    # 1. 类别检测数对比
    ax = axes[0, 0]
    x = np.arange(len(class_names))
    width = 0.35
    
    baseline_counts = [baseline_stats['class_counts'][i] for i in range(len(class_names))]
    optimized_counts = [optimized_stats['class_counts'][i] for i in range(len(class_names))]
    
    bars1 = ax.bar(x - width/2, baseline_counts, width, label='Baseline', alpha=0.8)
    bars2 = ax.bar(x + width/2, optimized_counts, width, label='Optimized', alpha=0.8)
    
    # 标注box和bottle的差异
    for i, (b, o) in enumerate(zip(baseline_counts, optimized_counts)):
        if class_names[i] in ['box', 'bottle']:
            diff = o - b
            color = 'green' if diff < 0 else 'red'
            ax.text(i, max(b, o) + 50, f'{diff:+d}', ha='center', color=color, fontweight='bold')
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Detection Count')
    ax.set_title('Detections per Class')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 2. 置信度分布对比
    ax = axes[0, 1]
    ax.hist(baseline_stats['score_distribution'], bins=50, alpha=0.6, label='Baseline', color='blue')
    ax.hist(optimized_stats['score_distribution'], bins=50, alpha=0.6, label='Optimized', color='orange')
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Frequency')
    ax.set_title('Confidence Score Distribution')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 3. Box类别置信度分布
    ax = axes[0, 2]
    box_idx = 1
    if box_idx in baseline_stats['class_scores'] and box_idx in optimized_stats['class_scores']:
        ax.hist(baseline_stats['class_scores'][box_idx], bins=30, alpha=0.6, label='Baseline', color='blue')
        ax.hist(optimized_stats['class_scores'][box_idx], bins=30, alpha=0.6, label='Optimized', color='orange')
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Frequency')
    ax.set_title('Box Class - Score Distribution')
    ax.axvline(x=0.35, color='red', linestyle='--', label='Threshold (0.35)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 4. Bottle类别置信度分布
    ax = axes[1, 0]
    bottle_idx = 3
    if bottle_idx in baseline_stats['class_scores'] and bottle_idx in optimized_stats['class_scores']:
        ax.hist(baseline_stats['class_scores'][bottle_idx], bins=30, alpha=0.6, label='Baseline', color='blue')
        ax.hist(optimized_stats['class_scores'][bottle_idx], bins=30, alpha=0.6, label='Optimized', color='orange')
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Frequency')
    ax.set_title('Bottle Class - Score Distribution')
    ax.axvline(x=0.35, color='red', linestyle='--', label='Threshold (0.35)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 5. 整体统计对比
    ax = axes[1, 1]
    categories = ['Total\nDetections', 'Images with\nDetections', 'Avg per\nImage']
    baseline_values = [
        baseline_stats['total'],
        baseline_stats['images'],
        baseline_stats['avg_per_image']
    ]
    optimized_values = [
        optimized_stats['total'],
        optimized_stats['images'],
        optimized_stats['avg_per_image']
    ]
    
    x = np.arange(len(categories))
    bars1 = ax.bar(x - width/2, baseline_values, width, label='Baseline', alpha=0.8)
    bars2 = ax.bar(x + width/2, optimized_values, width, label='Optimized', alpha=0.8)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}',
                   ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Count')
    ax.set_title('Overall Statistics')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 6. 过滤效果（仅对优化版本）
    ax = axes[1, 2]
    
    # 计算每个类别的平均置信度
    baseline_avg_scores = []
    optimized_avg_scores = []
    
    for i in range(len(class_names)):
        if i in baseline_stats['class_scores']:
            baseline_avg_scores.append(np.mean(baseline_stats['class_scores'][i]))
        else:
            baseline_avg_scores.append(0)
        
        if i in optimized_stats['class_scores']:
            optimized_avg_scores.append(np.mean(optimized_stats['class_scores'][i]))
        else:
            optimized_avg_scores.append(0)
    
    x = np.arange(len(class_names))
    bars1 = ax.bar(x - width/2, baseline_avg_scores, width, label='Baseline', alpha=0.8)
    bars2 = ax.bar(x + width/2, optimized_avg_scores, width, label='Optimized', alpha=0.8)
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Average Confidence')
    ax.set_title('Average Confidence per Class')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Comparison plot saved to: {output_path}")
    
    return fig

def print_summary(baseline_stats, optimized_stats):
    """打印对比摘要"""
    
    class_names = [
        'pillow', 'box', 'book', 'bottle', 'chair',
        'mug', 'door', 'shelf', 'plate', 'sofa'
    ]
    
    print("\n" + "="*70)
    print("  📊 Baseline vs Optimized - Summary Report")
    print("="*70)
    
    print("\n  Overall Statistics:")
    print(f"    {'Metric':<25} {'Baseline':>15} {'Optimized':>15} {'Change':>15}")
    print(f"    {'-'*25} {'-'*15} {'-'*15} {'-'*15}")
    
    total_diff = optimized_stats['total'] - baseline_stats['total']
    total_pct = (total_diff / baseline_stats['total'] * 100) if baseline_stats['total'] > 0 else 0
    
    print(f"    {'Total Detections':<25} {baseline_stats['total']:>15} {optimized_stats['total']:>15} {total_diff:>+11} ({total_pct:+.1f}%)")
    print(f"    {'Images':<25} {baseline_stats['images']:>15} {optimized_stats['images']:>15} {optimized_stats['images']-baseline_stats['images']:>+15}")
    print(f"    {'Avg per Image':<25} {baseline_stats['avg_per_image']:>15.2f} {optimized_stats['avg_per_image']:>15.2f} {optimized_stats['avg_per_image']-baseline_stats['avg_per_image']:>+15.2f}")
    
    print("\n  Per-Class Analysis:")
    print(f"    {'Class':<10} {'Baseline':>10} {'Optimized':>10} {'Change':>10} {'Avg Conf (Base)':>16} {'Avg Conf (Opt)':>16}")
    print(f"    {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*16} {'-'*16}")
    
    for i, name in enumerate(class_names):
        base_count = baseline_stats['class_counts'][i]
        opt_count = optimized_stats['class_counts'][i]
        diff = opt_count - base_count
        
        base_avg = np.mean(baseline_stats['class_scores'][i]) if i in baseline_stats['class_scores'] else 0
        opt_avg = np.mean(optimized_stats['class_scores'][i]) if i in optimized_stats['class_scores'] else 0
        
        indicator = ""
        if name in ['box', 'bottle']:
            indicator = " 🔍"
        
        print(f"    {name:<10} {base_count:>10} {opt_count:>10} {diff:>+10} {base_avg:>16.3f} {opt_avg:>16.3f}{indicator}")
    
    print("\n  Key Improvements:")
    box_reduction = baseline_stats['class_counts'][1] - optimized_stats['class_counts'][1]
    bottle_reduction = baseline_stats['class_counts'][3] - optimized_stats['class_counts'][3]
    
    if box_reduction > 0:
        print(f"    ✅ Box detections reduced by {box_reduction} ({box_reduction/baseline_stats['class_counts'][1]*100:.1f}%)")
    if bottle_reduction > 0:
        print(f"    ✅ Bottle detections reduced by {bottle_reduction} ({bottle_reduction/baseline_stats['class_counts'][3]*100:.1f}%)")
    
    print()

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Compare baseline and optimized predictions')
    parser.add_argument('--baseline', type=str, required=True,
                        help='Baseline predictions JSON file')
    parser.add_argument('--optimized', type=str, required=True,
                        help='Optimized predictions JSON file')
    parser.add_argument('--output', type=str, default='comparison.png',
                        help='Output plot filename')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("  🔍 Comparing Baseline vs Optimized Predictions")
    print("="*70)
    
    # 检查文件
    if not Path(args.baseline).exists():
        print(f"\n❌ Baseline file not found: {args.baseline}")
        return
    
    if not Path(args.optimized).exists():
        print(f"\n❌ Optimized file not found: {args.optimized}")
        return
    
    print(f"\n  Loading predictions...")
    print(f"    Baseline:  {args.baseline}")
    print(f"    Optimized: {args.optimized}")
    
    # 加载预测
    baseline_preds = load_predictions(args.baseline)
    optimized_preds = load_predictions(args.optimized)
    
    print(f"    ✅ Loaded {len(baseline_preds)} baseline predictions")
    print(f"    ✅ Loaded {len(optimized_preds)} optimized predictions")
    
    # 分析
    print(f"\n  Analyzing...")
    baseline_stats = analyze_predictions(baseline_preds)
    optimized_stats = analyze_predictions(optimized_preds)
    
    # 打印摘要
    print_summary(baseline_stats, optimized_stats)
    
    # 绘图
    print(f"\n  Generating comparison plots...")
    plot_comparison(baseline_stats, optimized_stats, args.output)
    
    print("\n" + "="*70)
    print("  ✅ Comparison Complete!")
    print("="*70)
    print(f"\n  📄 Output: {args.output}")
    print()

if __name__ == '__main__':
    main()
