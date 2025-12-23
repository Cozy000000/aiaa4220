"""
可视化超参数搜索结果
生成热力图和趋势图
"""
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description='Visualize hyperparameter search results')
    parser.add_argument('--input', type=str, required=True,
                        help='Input JSON file from hyperparameter_search.py')
    parser.add_argument('--output', type=str, default='hyperparameter_search_plots.png',
                        help='Output image file')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 加载结果
    print(f"📥 Loading results from {args.input}")
    with open(args.input, 'r') as f:
        data = json.load(f)
    
    results = data['all_results']
    best = data['best_result']
    
    # 提取数据
    conf_values = sorted(list(set(r['conf'] for r in results)))
    iou_values = sorted(list(set(r['iou'] for r in results)))
    
    # 创建mAP矩阵
    mAP_matrix = np.zeros((len(iou_values), len(conf_values)))
    
    for result in results:
        conf_idx = conf_values.index(result['conf'])
        iou_idx = iou_values.index(result['iou'])
        mAP_matrix[iou_idx, conf_idx] = result['mAP']
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('YOLO Hyperparameter Search Results', fontsize=16, fontweight='bold')
    
    # 1. 热力图
    ax1 = axes[0, 0]
    sns.heatmap(mAP_matrix, 
                xticklabels=[f'{c:.3f}' for c in conf_values],
                yticklabels=[f'{i:.2f}' for i in iou_values],
                annot=True, fmt='.4f', cmap='YlOrRd', ax=ax1, cbar_kws={'label': 'mAP@0.5'})
    ax1.set_xlabel('Confidence Threshold', fontweight='bold')
    ax1.set_ylabel('IoU Threshold', fontweight='bold')
    ax1.set_title('mAP Heatmap: Conf vs IoU')
    
    # 标记最佳点
    best_conf_idx = conf_values.index(best['conf'])
    best_iou_idx = iou_values.index(best['iou'])
    ax1.scatter(best_conf_idx + 0.5, best_iou_idx + 0.5, 
                marker='*', s=500, c='blue', edgecolors='white', linewidths=2,
                label=f"Best: conf={best['conf']:.3f}, iou={best['iou']:.2f}")
    ax1.legend(loc='upper right')
    
    # 2. Confidence vs mAP (平均所有IoU)
    ax2 = axes[0, 1]
    conf_avg_map = {}
    for conf in conf_values:
        maps = [r['mAP'] for r in results if r['conf'] == conf]
        conf_avg_map[conf] = np.mean(maps)
    
    ax2.plot(list(conf_avg_map.keys()), list(conf_avg_map.values()), 
             marker='o', linewidth=2, markersize=6)
    ax2.axvline(best['conf'], color='red', linestyle='--', alpha=0.7, 
                label=f"Best conf={best['conf']:.3f}")
    ax2.set_xlabel('Confidence Threshold', fontweight='bold')
    ax2.set_ylabel('Average mAP@0.5', fontweight='bold')
    ax2.set_title('Confidence Threshold vs mAP (averaged over IoU)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. IoU vs mAP (平均所有Conf)
    ax3 = axes[1, 0]
    iou_avg_map = {}
    for iou in iou_values:
        maps = [r['mAP'] for r in results if r['iou'] == iou]
        iou_avg_map[iou] = np.mean(maps)
    
    ax3.plot(list(iou_avg_map.keys()), list(iou_avg_map.values()), 
             marker='s', linewidth=2, markersize=6, color='green')
    ax3.axvline(best['iou'], color='red', linestyle='--', alpha=0.7,
                label=f"Best IoU={best['iou']:.2f}")
    ax3.set_xlabel('IoU Threshold', fontweight='bold')
    ax3.set_ylabel('Average mAP@0.5', fontweight='bold')
    ax3.set_title('IoU Threshold vs mAP (averaged over Conf)')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 4. Top 20结果条形图
    ax4 = axes[1, 1]
    top_20 = sorted(results, key=lambda x: x['mAP'], reverse=True)[:20]
    labels = [f"C:{r['conf']:.3f}\nI:{r['iou']:.2f}" for r in top_20]
    maps = [r['mAP'] for r in top_20]
    
    colors = ['red' if (r['conf'] == best['conf'] and r['iou'] == best['iou']) 
              else 'steelblue' for r in top_20]
    
    bars = ax4.barh(range(len(top_20)), maps, color=colors)
    ax4.set_yticks(range(len(top_20)))
    ax4.set_yticklabels(labels, fontsize=8)
    ax4.set_xlabel('mAP@0.5', fontweight='bold')
    ax4.set_title('Top 20 Parameter Combinations')
    ax4.grid(True, alpha=0.3, axis='x')
    ax4.invert_yaxis()
    
    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars, maps)):
        ax4.text(val, i, f' {val:.4f}', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"✅ Visualization saved to {args.output}")
    
    # 打印统计信息
    print(f"\n📊 Statistics:")
    print(f"  Total combinations tested: {len(results)}")
    print(f"  Best mAP: {best['mAP']:.4f}")
    print(f"  Best conf: {best['conf']:.3f}")
    print(f"  Best IoU: {best['iou']:.2f}")
    print(f"  mAP range: [{min(r['mAP'] for r in results):.4f}, {max(r['mAP'] for r in results):.4f}]")
    
    # 分析趋势
    print(f"\n📈 Trends:")
    
    # Confidence趋势
    best_conf_map = max(conf_avg_map.values())
    worst_conf_map = min(conf_avg_map.values())
    print(f"  Confidence impact: {(best_conf_map - worst_conf_map) / worst_conf_map * 100:.1f}% variation")
    
    # IoU趋势
    best_iou_map = max(iou_avg_map.values())
    worst_iou_map = min(iou_avg_map.values())
    print(f"  IoU impact: {(best_iou_map - worst_iou_map) / worst_iou_map * 100:.1f}% variation")
    
    print()

if __name__ == '__main__':
    main()
