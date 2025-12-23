"""
可视化贝叶斯优化结果
"""
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description='Visualize Bayesian optimization results')
    parser.add_argument('--input', type=str, required=True,
                        help='Input JSON file from bayesian_hyperparameter_search.py')
    parser.add_argument('--output', type=str, default='bayesian_search_plots.png',
                        help='Output image file')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print(f"📥 Loading results from {args.input}")
    with open(args.input, 'r') as f:
        data = json.load(f)
    
    trials = data['all_trials']
    best = data['best_result']
    
    # 创建图表
    fig = plt.figure(figsize=(18, 12))
    
    # 1. 优化历史
    ax1 = plt.subplot(2, 3, 1)
    trial_nums = [t['trial'] + 1 for t in trials]
    maps = [t['mAP'] for t in trials]
    best_so_far = np.maximum.accumulate(maps)
    
    ax1.plot(trial_nums, maps, 'o-', alpha=0.6, label='Trial mAP')
    ax1.plot(trial_nums, best_so_far, 'r-', linewidth=2, label='Best so far')
    ax1.axhline(best['mAP'], color='green', linestyle='--', alpha=0.7, 
                label=f"Best: {best['mAP']:.4f}")
    ax1.set_xlabel('Trial', fontweight='bold')
    ax1.set_ylabel('mAP@0.5', fontweight='bold')
    ax1.set_title('Optimization History')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Conf vs mAP
    ax2 = plt.subplot(2, 3, 2)
    confs = [t['conf'] for t in trials]
    ax2.scatter(confs, maps, c=trial_nums, cmap='viridis', alpha=0.6, s=50)
    ax2.scatter(best['conf'], best['mAP'], color='red', s=200, marker='*', 
                edgecolors='white', linewidths=2, label='Best', zorder=5)
    ax2.set_xlabel('Confidence Threshold', fontweight='bold')
    ax2.set_ylabel('mAP@0.5', fontweight='bold')
    ax2.set_title('Confidence vs mAP')
    ax2.set_xscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. IoU vs mAP
    ax3 = plt.subplot(2, 3, 3)
    ious = [t['iou'] for t in trials]
    scatter = ax3.scatter(ious, maps, c=trial_nums, cmap='viridis', alpha=0.6, s=50)
    ax3.scatter(best['iou'], best['mAP'], color='red', s=200, marker='*',
                edgecolors='white', linewidths=2, label='Best', zorder=5)
    ax3.set_xlabel('IoU Threshold', fontweight='bold')
    ax3.set_ylabel('mAP@0.5', fontweight='bold')
    ax3.set_title('IoU vs mAP')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax3, label='Trial Number')
    
    # 4. 2D参数空间
    ax4 = plt.subplot(2, 3, 4)
    scatter = ax4.scatter(confs, ious, c=maps, cmap='YlOrRd', s=100, alpha=0.7)
    ax4.scatter(best['conf'], best['iou'], color='blue', s=300, marker='*',
                edgecolors='white', linewidths=2, label='Best', zorder=5)
    ax4.set_xlabel('Confidence Threshold', fontweight='bold')
    ax4.set_ylabel('IoU Threshold', fontweight='bold')
    ax4.set_title('Parameter Space Exploration')
    ax4.set_xscale('log')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax4, label='mAP@0.5')
    
    # 5. mAP分布直方图
    ax5 = plt.subplot(2, 3, 5)
    ax5.hist(maps, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
    ax5.axvline(best['mAP'], color='red', linestyle='--', linewidth=2, 
                label=f"Best: {best['mAP']:.4f}")
    ax5.axvline(np.mean(maps), color='green', linestyle='--', linewidth=2,
                label=f"Mean: {np.mean(maps):.4f}")
    ax5.set_xlabel('mAP@0.5', fontweight='bold')
    ax5.set_ylabel('Frequency', fontweight='bold')
    ax5.set_title('mAP Distribution')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. 预测数量分布
    ax6 = plt.subplot(2, 3, 6)
    pred_counts = [t['total_predictions'] for t in trials]
    ax6.scatter(pred_counts, maps, c=trial_nums, cmap='viridis', alpha=0.6, s=50)
    best_pred = next(t['total_predictions'] for t in trials 
                     if abs(t['conf'] - best['conf']) < 1e-6 and abs(t['iou'] - best['iou']) < 1e-4)
    ax6.scatter(best_pred, best['mAP'], color='red', s=200, marker='*',
                edgecolors='white', linewidths=2, label='Best', zorder=5)
    ax6.set_xlabel('Total Predictions', fontweight='bold')
    ax6.set_ylabel('mAP@0.5', fontweight='bold')
    ax6.set_title('Prediction Count vs mAP')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.suptitle('Bayesian Hyperparameter Optimization Results', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"✅ Visualization saved to {args.output}")
    
    # 统计信息
    print(f"\n📊 Statistics:")
    print(f"  Total trials: {len(trials)}")
    print(f"  Best mAP: {best['mAP']:.4f} (trial {best['trial'] + 1})")
    print(f"  Mean mAP: {np.mean(maps):.4f}")
    print(f"  Std mAP: {np.std(maps):.4f}")
    print(f"  Min mAP: {np.min(maps):.4f}")
    print(f"  Max mAP: {np.max(maps):.4f}")
    print(f"\n🏆 Best parameters:")
    print(f"  Confidence: {best['conf']:.6f}")
    print(f"  IoU: {best['iou']:.4f}")
    print()

if __name__ == '__main__':
    main()
