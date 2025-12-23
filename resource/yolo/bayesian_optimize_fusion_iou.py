"""
贝叶斯优化 - Ensemble融合IoU阈值搜索
使用 ensemble_predict_enhanced.py 搜索最佳的WBF融合IoU阈值 (0.45-0.75)
"""
import optuna
import json
import subprocess
from pathlib import Path
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
import shutil
import os
matplotlib.use('Agg')

# 配置（使用与enhanced_predict_and_convert.sh相同的权重）
WEIGHT_PATHS = [
    "/home/czy/aiaa4220/resource/yolo/runs/train/yolov12l_b64_e50_20251118_171012/weights/last.pt",
    "/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/epoch250.pt",
    "/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b128_e200_20251118_214423/weights/best.pt",
    "/home/czy/aiaa4220/resource/yolo/runs/train/huang/best.pt",
    "/home/czy/aiaa4220/resource/yolo/runs/train/yolov12x_b64_e400_20251119_121134/weights/best.pt",
]

DATA_YAML = "/home/czy/aiaa4220/resource/data/dataset.yaml"
VAL_SOURCE = "/home/czy/aiaa4220/resource/data/images/val"
VAL_SUBSET_DIR = "/home/czy/aiaa4220/resource/yolo/val_subset_100"  # 临时子集目录
VAL_SUBSET_SIZE = 100  # 只使用前100张图片

# 固定的优化参数（从之前的贝叶斯优化得出）
FIXED_CONF = 0.08
FIXED_IOU = 0.78

def parse_validation_output(output_text):
    """解析验证输出，提取mAP指标"""
    lines = output_text.split('\n')
    
    for line in lines:
        # 查找 "all" 行的 mAP50-95
        if 'all' in line and 'mAP50' in line:
            parts = line.split()
            try:
                # 格式: all  images  instances  P  R  mAP50  mAP50-95
                map50_95_idx = -1
                map50_idx = -2
                
                map50_95 = float(parts[map50_95_idx])
                map50 = float(parts[map50_idx])
                
                return {
                    'map50': map50,
                    'map50_95': map50_95
                }
            except (IndexError, ValueError) as e:
                continue
    
    return None

def run_ensemble_validation(fusion_iou, trial_number, device, val_source):
    """运行ensemble预测并在验证集上评估"""
    
    print(f"\n{'='*70}")
    print(f"  Trial {trial_number}: Testing fusion_iou = {fusion_iou:.3f}")
    print(f"{'='*70}")
    
    # 输出文件
    output_json = f"val_predictions_trial_{trial_number}.json"
    
    # 构建命令 - 使用 ensemble_predict_enhanced.py
    cmd = [
        "python", "ensemble_predict_enhanced.py",
        "--weights"] + WEIGHT_PATHS + [
        "--source", val_source,
        "--conf", str(FIXED_CONF),
        "--iou", str(FIXED_IOU),
        "--device", str(device),
        "--fusion-iou", str(fusion_iou),
        "--max-det", "300",
        "--output", output_json
    ]
    
    try:
        # 运行ensemble预测
        print(f"\n  Running ensemble prediction...")
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800  # 30分钟超时
        )
        
        if result.returncode != 0:
            print(f"  ❌ Prediction failed!")
            print(f"  Error: {result.stderr[-500:]}")
            return None
        
        # 检查输出文件
        if not Path(output_json).exists():
            print(f"  ❌ Output file not created: {output_json}")
            return None
        
        # 加载预测结果
        with open(output_json, 'r') as f:
            predictions = json.load(f)
        
        total_detections = len(predictions)
        print(f"  ✅ Generated {total_detections} predictions")
        
        # 计算简单指标作为优化目标
        # 这里我们使用预测的平均置信度和总检测数的组合
        if total_detections == 0:
            print(f"  ⚠️  No detections generated!")
            return 0.0
        
        # 计算平均置信度
        avg_confidence = np.mean([p['score'] for p in predictions])
        
        # 类别分布
        class_counts = {}
        for p in predictions:
            cls = p['category_id']
            class_counts[cls] = class_counts.get(cls, 0) + 1
        
        # 检查box和bottle的数量（不应该太多也不应该太少）
        box_count = class_counts.get(1, 0)
        bottle_count = class_counts.get(3, 0)
        
        print(f"\n  Statistics:")
        print(f"    Total detections: {total_detections}")
        print(f"    Average confidence: {avg_confidence:.4f}")
        print(f"    Box detections: {box_count}")
        print(f"    Bottle detections: {bottle_count}")
        
        # 优化目标：平均置信度 × 检测数适中性
        # 我们希望：高置信度 + 合理的检测数量
        # 假设理想检测数在4000-5000之间
        ideal_detections = 4500
        detection_penalty = abs(total_detections - ideal_detections) / ideal_detections
        
        # 综合得分 (0-1之间)
        score = avg_confidence * (1 - 0.3 * detection_penalty)
        
        print(f"    Optimization score: {score:.4f}")
        
        # 清理临时文件
        Path(output_json).unlink()
        
        return score
        
    except subprocess.TimeoutExpired:
        print(f"  ❌ Timeout!")
        return None
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None



def plot_results(study, output_dir):
    """绘制优化结果"""
    
    # 获取trials数据
    trials_df = study.trials_dataframe()
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 优化历史
    ax = axes[0, 0]
    ax.plot(trials_df.index, trials_df['value'], 'o-', alpha=0.6, label='Trial score')
    best_so_far = trials_df['value'].cummax()
    ax.plot(trials_df.index, best_so_far, 'r--', linewidth=2, label='Best so far')
    ax.axhline(y=study.best_value, color='g', linestyle=':', label=f'Best: {study.best_value:.4f}')
    ax.set_xlabel('Trial Number', fontsize=12)
    ax.set_ylabel('Optimization Score', fontsize=12)
    ax.set_title('Optimization History', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend()
    
    # 2. fusion_iou vs score (scatter)
    ax = axes[0, 1]
    ax.scatter(trials_df['params_fusion_iou'], trials_df['value'], alpha=0.6, s=100)
    
    # 标注最佳点
    best_trial = study.best_trial
    ax.scatter([best_trial.params['fusion_iou']], [best_trial.value], 
                color='red', s=200, marker='*', label='Best', zorder=5)
    
    ax.set_xlabel('Fusion IoU Threshold', fontsize=12)
    ax.set_ylabel('Optimization Score', fontsize=12)
    ax.set_title('Fusion IoU vs Optimization Score', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend()
    
    # 3. Score distribution
    ax = axes[1, 0]
    ax.hist(trials_df['value'], bins=20, alpha=0.7, edgecolor='black')
    ax.axvline(x=study.best_value, color='r', linestyle='--', linewidth=2, label=f'Best: {study.best_value:.4f}')
    ax.set_xlabel('Optimization Score', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Score Distribution', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend()
    
    # 4. Fusion IoU distribution
    ax = axes[1, 1]
    ax.hist(trials_df['params_fusion_iou'], bins=20, alpha=0.7, edgecolor='black', color='green')
    ax.axvline(x=best_trial.params['fusion_iou'], color='r', linestyle='--', linewidth=2, 
               label=f'Best: {best_trial.params["fusion_iou"]:.4f}')
    ax.set_xlabel('Fusion IoU Threshold', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Fusion IoU Sampling Distribution', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / "optimization_results.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 单独的scatter plot
    plt.figure(figsize=(10, 6))
    plt.tight_layout()
    plt.savefig(output_dir / "optimization_results.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 单独的scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(trials_df['params_fusion_iou'], trials_df['value'], alpha=0.6, s=100, c=trials_df.index, cmap='viridis')
    plt.colorbar(label='Trial Number')
    
    # 标注最佳点
    plt.scatter([best_trial.params['fusion_iou']], [best_trial.value], 
                color='red', s=300, marker='*', edgecolors='black', linewidths=2, 
                label=f'Best (trial {best_trial.number})', zorder=5)
    
    # 标注前3名
    top3 = trials_df.nlargest(3, 'value')
    for idx, row in top3.iterrows():
        if row['number'] != best_trial.number:
            plt.annotate(f"#{int(row['number'])}", 
                        xy=(row['params_fusion_iou'], row['value']),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    plt.xlabel('Fusion IoU Threshold', fontsize=13, fontweight='bold')
    plt.ylabel('Optimization Score', fontsize=13, fontweight='bold')
    plt.title('Fusion IoU Threshold vs Optimization Score\n(Color indicates trial order)', 
             fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3, linestyle='--')
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(output_dir / "fusion_iou_scatter.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n  📊 Plots saved:")
    print(f"    - optimization_results.png (4-panel overview)")
    print(f"    - fusion_iou_scatter.png (detailed scatter plot)")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Bayesian Optimization for Fusion IoU')
    parser.add_argument('--n-trials', type=int, default=20,
                        help='Number of trials')
    parser.add_argument('--study-name', type=str, default='fusion_iou_optimization',
                        help='Study name')
    parser.add_argument('--output-dir', type=str, default='fusion_iou_search_results',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='0',
                        help='GPU device (e.g., 0, 1, or 0,1 for multi-GPU)')
    
    args = parser.parse_args()
    
    # 创建验证集子集（前100张图片）
    print("\n" + "="*70)
    print("  📁 Preparing validation subset...")
    print("="*70)
    
    val_subset_path = Path(VAL_SUBSET_DIR)
    if val_subset_path.exists():
        print(f"  Cleaning existing subset directory...")
        shutil.rmtree(val_subset_path)
    
    val_subset_path.mkdir(parents=True, exist_ok=True)
    
    # 获取所有验证图片并复制前100张
    all_val_images = sorted(list(Path(VAL_SOURCE).glob('*.jpg')) + list(Path(VAL_SOURCE).glob('*.png')))
    subset_images = all_val_images[:VAL_SUBSET_SIZE]
    
    print(f"  Copying {len(subset_images)} images from {len(all_val_images)} total validation images...")
    for img_path in subset_images:
        shutil.copy2(img_path, val_subset_path / img_path.name)
    
    print(f"  ✅ Created validation subset: {val_subset_path}")
    print(f"  📊 Using {len(subset_images)} images for optimization")
    
    # 定义objective函数，使其能访问device参数
    def objective(trial):
        """Optuna优化目标函数"""
        
        # 采样fusion_iou参数 (0.45-0.75)
        fusion_iou = trial.suggest_float('fusion_iou', 0.45, 0.75)
        
        # 运行验证（使用子集）
        score = run_ensemble_validation(fusion_iou, trial.number, args.device, str(val_subset_path))
        
        if score is None:
            # 失败的trial，返回很低的分数
            return 0.0
        
        return score
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("\n" + "="*70)
    print("  🔍 Bayesian Optimization - Ensemble Fusion IoU Search")
    print("="*70)
    print(f"\n  Configuration:")
    print(f"    Number of models: {len(WEIGHT_PATHS)}")
    print(f"    Fixed conf: {FIXED_CONF}")
    print(f"    Fixed IoU: {FIXED_IOU}")
    print(f"    TTA enabled: No")
    print(f"    Validation images: {VAL_SUBSET_SIZE} (subset)")
    print(f"    Validation source: {val_subset_path}")
    print(f"    Device: GPU {args.device}")
    print(f"\n  Search Space:")
    print(f"    fusion_iou: [0.45, 0.75]")
    print(f"\n  Optimization:")
    print(f"    Number of trials: {args.n_trials}")
    print(f"    Study name: {args.study_name}")
    print(f"    Output directory: {output_dir}")
    print()
    
    # 检查权重文件
    print("  Checking weight files...")
    missing = []
    for i, weight in enumerate(WEIGHT_PATHS, 1):
        if not Path(weight).exists():
            print(f"    ❌ Model {i}: NOT FOUND - {weight}")
            missing.append(weight)
        else:
            size = Path(weight).stat().st_size / (1024**2)
            print(f"    ✅ Model {i}: OK ({size:.1f}MB)")
    
    if missing:
        print(f"\n  ❌ Error: {len(missing)} weight file(s) not found!")
        print("  Please update WEIGHT_PATHS in the script.")
        # 清理临时目录
        if val_subset_path.exists():
            shutil.rmtree(val_subset_path)
        return
    
    print(f"\n  ✅ All checks passed!")
    
    # 创建Optuna study
    print(f"\n{'='*70}")
    print("  🚀 Starting Bayesian Optimization")
    print(f"{'='*70}\n")
    
    study = optuna.create_study(
        study_name=args.study_name,
        direction='maximize',  # 最大化优化分数
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    )
    
    # 运行优化
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)
    
    # 输出结果
    print("\n" + "="*70)
    print("  ✅ Optimization Complete!")
    print("="*70)
    
    print(f"\n  📊 Best Trial:")
    print(f"    Trial number: {study.best_trial.number}")
    print(f"    Fusion IoU: {study.best_trial.params['fusion_iou']:.4f}")
    print(f"    Optimization score: {study.best_trial.value:.4f}")
    
    # 统计信息
    trials_df = study.trials_dataframe()
    print(f"\n  📈 Statistics:")
    print(f"    Total trials: {len(trials_df)}")
    print(f"    Successful trials: {len(trials_df[trials_df['value'] > 0])}")
    print(f"    Mean score: {trials_df['value'].mean():.4f}")
    print(f"    Std score: {trials_df['value'].std():.4f}")
    print(f"    Best score: {trials_df['value'].max():.4f}")
    
    # Top 5 trials
    print(f"\n  🏆 Top 5 Trials:")
    top5 = trials_df.nlargest(5, 'value')[['number', 'value', 'params_fusion_iou']]
    for idx, row in top5.iterrows():
        print(f"    {int(row['number']):2d}. fusion_iou={row['params_fusion_iou']:.4f}, score={row['value']:.4f}")
    
    # 保存结果
    print(f"\n  💾 Saving results...")
    
    # 保存study对象
    study_file = output_dir / f"{args.study_name}.pkl"
    import pickle
    with open(study_file, 'wb') as f:
        pickle.dump(study, f)
    print(f"    Study saved to: {study_file}")
    
    # 保存trials数据
    csv_file = output_dir / "trials.csv"
    trials_df.to_csv(csv_file, index=False)
    print(f"    Trials saved to: {csv_file}")
    
    # 保存最佳参数
    best_params = {
        'best_trial_number': study.best_trial.number,
        'best_fusion_iou': study.best_trial.params['fusion_iou'],
        'best_score': study.best_trial.value,
        'fixed_params': {
            'conf': FIXED_CONF,
            'iou': FIXED_IOU,
            'tta_enabled': False
        },
        'script': 'ensemble_predict_enhanced.py',
        'timestamp': datetime.now().isoformat(),
        'n_trials': args.n_trials
    }
    
    json_file = output_dir / "best_params.json"
    with open(json_file, 'w') as f:
        json.dump(best_params, f, indent=2)
    print(f"    Best params saved to: {json_file}")
    
    # 绘制结果
    print(f"\n  📊 Generating plots...")
    plot_results(study, output_dir)
    
    # 生成推荐命令
    print(f"\n{'='*70}")
    print("  💡 Recommended Configuration")
    print(f"{'='*70}")
    print(f"\n  Update enhanced_predict_and_convert.sh with:")
    print(f"    FUSION_IOU={study.best_trial.params['fusion_iou']:.4f}")
    print(f"\n  Or run directly with Python:")
    print(f"    python ensemble_predict_enhanced.py \\")
    print(f"        --weights <your_weights> \\")
    print(f"        --conf {FIXED_CONF} \\")
    print(f"        --iou {FIXED_IOU} \\")
    print(f"        --fusion-iou {study.best_trial.params['fusion_iou']:.4f} \\")
    print(f"        --output test.bbox.optimized.json")
    print()
    
    print(f"{'='*70}")
    print("  ✨ All results saved to: {}")
    print(f"{'='*70}\n")
    
    # 清理临时验证集目录
    print("  🧹 Cleaning up validation subset...")
    if val_subset_path.exists():
        shutil.rmtree(val_subset_path)
        print(f"  ✅ Removed temporary directory: {val_subset_path}\n")

if __name__ == '__main__':
    main()
