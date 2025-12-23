"""
绘制贝叶斯优化结果的可视化图
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 读取数据
json_file = "bayesian_yolov12l_b64_e50_20251118_171012_20251124_213616.json"
with open(json_file, 'r') as f:
    data = json.load(f)

# 提取数据
trials = data['all_trials']
confs = [t['conf'] for t in trials]
ious = [t['iou'] for t in trials]
maps = [t['mAP'] for t in trials]
preds = [t['total_predictions'] for t in trials]

# 最佳结果
best = data['best_result']

# 创建图形
fig = plt.figure(figsize=(16, 12))

# ============ 图1: Conf vs mAP ============
ax1 = fig.add_subplot(2, 2, 1)
scatter1 = ax1.scatter(confs, maps, c=ious, cmap='viridis', s=80, alpha=0.7, edgecolors='white')
ax1.axhline(y=best['mAP'], color='r', linestyle='--', alpha=0.5, label=f'Best mAP: {best["mAP"]:.6f}')
ax1.axvline(x=best['conf'], color='g', linestyle='--', alpha=0.5, label=f'Best conf: {best["conf"]:.4f}')
ax1.scatter([best['conf']], [best['mAP']], c='red', s=200, marker='*', zorder=5, label='Best Trial')
ax1.set_xlabel('Confidence Threshold', fontsize=12)
ax1.set_ylabel('mAP@0.5:0.95', fontsize=12)
ax1.set_title('Confidence vs mAP (colored by IoU)', fontsize=14)
ax1.legend(loc='lower right')
plt.colorbar(scatter1, ax=ax1, label='IoU Threshold')
ax1.grid(True, alpha=0.3)

# ============ 图2: IoU vs mAP ============
ax2 = fig.add_subplot(2, 2, 2)
scatter2 = ax2.scatter(ious, maps, c=confs, cmap='plasma', s=80, alpha=0.7, edgecolors='white')
ax2.axhline(y=best['mAP'], color='r', linestyle='--', alpha=0.5, label=f'Best mAP: {best["mAP"]:.6f}')
ax2.axvline(x=best['iou'], color='g', linestyle='--', alpha=0.5, label=f'Best IoU: {best["iou"]:.4f}')
ax2.scatter([best['iou']], [best['mAP']], c='red', s=200, marker='*', zorder=5, label='Best Trial')
ax2.set_xlabel('IoU Threshold', fontsize=12)
ax2.set_ylabel('mAP@0.5:0.95', fontsize=12)
ax2.set_title('IoU vs mAP (colored by Conf)', fontsize=14)
ax2.legend(loc='lower right')
plt.colorbar(scatter2, ax=ax2, label='Confidence')
ax2.grid(True, alpha=0.3)

# ============ 图3: 3D 散点图 (Conf, IoU, mAP) ============
ax3 = fig.add_subplot(2, 2, 3, projection='3d')
scatter3 = ax3.scatter(confs, ious, maps, c=maps, cmap='RdYlGn', s=60, alpha=0.8)
ax3.scatter([best['conf']], [best['iou']], [best['mAP']], c='red', s=300, marker='*', label='Best')
ax3.set_xlabel('Confidence', fontsize=10)
ax3.set_ylabel('IoU', fontsize=10)
ax3.set_zlabel('mAP', fontsize=10)
ax3.set_title('3D: Conf × IoU × mAP', fontsize=14)
plt.colorbar(scatter3, ax=ax3, label='mAP', shrink=0.6)

# ============ 图4: 热力图 (Conf vs IoU, mAP as color) ============
ax4 = fig.add_subplot(2, 2, 4)

# 创建网格进行插值
from scipy.interpolate import griddata

# 定义网格
conf_range = np.linspace(min(confs), max(confs), 50)
iou_range = np.linspace(min(ious), max(ious), 50)
conf_grid, iou_grid = np.meshgrid(conf_range, iou_range)

# 插值
points = np.array(list(zip(confs, ious)))
values = np.array(maps)
map_grid = griddata(points, values, (conf_grid, iou_grid), method='cubic')

# 绘制热力图
contour = ax4.contourf(conf_grid, iou_grid, map_grid, levels=20, cmap='RdYlGn', alpha=0.8)
ax4.scatter(confs, ious, c='black', s=30, alpha=0.5, label='Trials')
ax4.scatter([best['conf']], [best['iou']], c='red', s=200, marker='*', zorder=5, label='Best')
ax4.set_xlabel('Confidence Threshold', fontsize=12)
ax4.set_ylabel('IoU Threshold', fontsize=12)
ax4.set_title('Hyperparameter Heatmap (mAP)', fontsize=14)
ax4.legend(loc='upper right')
plt.colorbar(contour, ax=ax4, label='mAP@0.5:0.95')

plt.tight_layout()
plt.savefig('bayesian_optimization_visualization.png', dpi=150, bbox_inches='tight')
plt.savefig('bayesian_optimization_visualization.pdf', bbox_inches='tight')
print("✅ 图像已保存: bayesian_optimization_visualization.png")

# ============ 额外图: 优化历史 ============
fig2, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图: mAP 随 trial 变化
ax_left = axes[0]
trial_nums = list(range(len(maps)))
ax_left.plot(trial_nums, maps, 'b-o', alpha=0.6, markersize=4, label='mAP per trial')
ax_left.axhline(y=best['mAP'], color='r', linestyle='--', label=f'Best: {best["mAP"]:.6f}')
ax_left.fill_between(trial_nums, min(maps), maps, alpha=0.2)
ax_left.set_xlabel('Trial Number', fontsize=12)
ax_left.set_ylabel('mAP@0.5:0.95', fontsize=12)
ax_left.set_title('Optimization History', fontsize=14)
ax_left.legend()
ax_left.grid(True, alpha=0.3)

# 右图: 预测数量 vs mAP
ax_right = axes[1]
scatter_right = ax_right.scatter(preds, maps, c=trial_nums, cmap='coolwarm', s=60, alpha=0.7)
ax_right.scatter([trials[best['trial']]['total_predictions']], [best['mAP']], 
                  c='red', s=200, marker='*', zorder=5, label='Best Trial')
ax_right.set_xlabel('Total Predictions', fontsize=12)
ax_right.set_ylabel('mAP@0.5:0.95', fontsize=12)
ax_right.set_title('Predictions vs mAP', fontsize=14)
ax_right.legend()
plt.colorbar(scatter_right, ax=ax_right, label='Trial Number')
ax_right.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('bayesian_optimization_history.png', dpi=150, bbox_inches='tight')
print("✅ 图像已保存: bayesian_optimization_history.png")

# 打印统计信息
print("\n" + "="*60)
print("📊 贝叶斯优化结果统计")
print("="*60)
print(f"总试验次数: {len(trials)}")
print(f"最佳 mAP: {best['mAP']:.6f}")
print(f"最佳 Conf: {best['conf']:.4f}")
print(f"最佳 IoU: {best['iou']:.4f}")
print(f"最佳 Trial: #{best['trial']}")
print(f"\nmAP 范围: [{min(maps):.6f}, {max(maps):.6f}]")
print(f"mAP 标准差: {np.std(maps):.6f}")
print(f"达到最佳 mAP 的试验数: {sum(1 for m in maps if abs(m - best['mAP']) < 1e-6)}")

plt.show()
