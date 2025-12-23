"""
TTA配置对比实验脚本
自动运行多组TTA配置，对比性能差异
"""
import subprocess
import time
import json
from pathlib import Path
from datetime import datetime

# 实验配置
EXPERIMENTS = {
    "baseline": {
        "desc": "基线（无TTA）",
        "args": {
            "enable_tta": False,
            "conf": 0.25,
        }
    },
    "multiscale_2": {
        "desc": "双尺度TTA",
        "args": {
            "enable_tta": True,
            "tta_scales": [640, 800],
            "tta_flip": False,
            "conf": 0.20,
        }
    },
    "multiscale_3": {
        "desc": "三尺度TTA（推荐）",
        "args": {
            "enable_tta": True,
            "tta_scales": [640, 800, 1024],
            "tta_flip": False,
            "conf": 0.20,
        }
    },
    "multiscale_flip": {
        "desc": "三尺度+翻转TTA",
        "args": {
            "enable_tta": True,
            "tta_scales": [640, 800, 1024],
            "tta_flip": True,
            "conf": 0.20,
        }
    },
    "full_tta": {
        "desc": "完整TTA（推荐提交）",
        "args": {
            "enable_tta": True,
            "tta_scales": [640, 800, 1024],
            "tta_flip": True,
            "tta_brightness": True,
            "conf": 0.20,
        }
    },
    "ultra_tta": {
        "desc": "极限TTA（4尺度）",
        "args": {
            "enable_tta": True,
            "tta_scales": [640, 800, 1024, 1280],
            "tta_flip": True,
            "tta_brightness": True,
            "tta_rotate": True,
            "conf": 0.15,
            "max_det": 500,
        }
    },
}

# 基础配置（所有实验共用）
BASE_CONFIG = {
    "weights": [
        "runs/detect/yolov12_train1/weights/best.pt",
        "runs/detect/yolov12_train2/weights/best.pt",
    ],
    "source": "../data/images/test",
    "iou": 0.55,
    "fusion_iou": 0.5,
    "device": "0",
}

def build_command(exp_name, config):
    """构建命令行"""
    cmd = ["python", "ensemble_predict_enhanced.py"]
    
    # 权重
    for w in BASE_CONFIG["weights"]:
        cmd.extend(["--weights", w])
    
    # 基础参数
    cmd.extend(["--source", BASE_CONFIG["source"]])
    cmd.extend(["--iou", str(BASE_CONFIG["iou"])])
    cmd.extend(["--fusion-iou", str(BASE_CONFIG["fusion_iou"])])
    cmd.extend(["--device", BASE_CONFIG["device"]])
    cmd.extend(["--output", f"results_{exp_name}.json"])
    
    # 实验特定参数
    args = config["args"]
    
    if args.get("conf"):
        cmd.extend(["--conf", str(args["conf"])])
    
    if args.get("enable_tta", False):
        cmd.append("--enable-tta")
        
        if "tta_scales" in args:
            cmd.append("--tta-scales")
            cmd.extend([str(s) for s in args["tta_scales"]])
        
        if args.get("tta_flip", False):
            cmd.append("--tta-flip")
        
        if args.get("tta_brightness", False):
            cmd.append("--tta-brightness")
        
        if args.get("tta_rotate", False):
            cmd.append("--tta-rotate")
    
    if "max_det" in args:
        cmd.extend(["--max-det", str(args["max_det"])])
    
    return cmd

def analyze_results(json_file):
    """分析预测结果"""
    with open(json_file, 'r') as f:
        predictions = json.load(f)
    
    total_detections = len(predictions)
    unique_images = len(set(p['image_id'] for p in predictions))
    
    # 类别统计
    class_counts = {}
    for pred in predictions:
        cls = pred['category_id']
        class_counts[cls] = class_counts.get(cls, 0) + 1
    
    # 置信度统计
    scores = [p['score'] for p in predictions]
    avg_score = sum(scores) / len(scores) if scores else 0
    
    return {
        "total_detections": total_detections,
        "unique_images": unique_images,
        "avg_detections_per_image": total_detections / unique_images if unique_images > 0 else 0,
        "class_counts": class_counts,
        "avg_confidence": avg_score,
        "min_confidence": min(scores) if scores else 0,
        "max_confidence": max(scores) if scores else 0,
    }

def run_experiment(exp_name, config):
    """运行单个实验"""
    print(f"\n{'='*80}")
    print(f"🧪 Experiment: {exp_name}")
    print(f"📝 Description: {config['desc']}")
    print(f"{'='*80}")
    
    # 构建命令
    cmd = build_command(exp_name, config)
    print(f"\n🚀 Command: {' '.join(cmd)}")
    
    # 执行
    start_time = time.time()
    try:
        subprocess.run(cmd, check=True)
        elapsed_time = time.time() - start_time
        
        # 分析结果
        output_file = f"results_{exp_name}.json"
        stats = analyze_results(output_file)
        
        return {
            "success": True,
            "elapsed_time": elapsed_time,
            "stats": stats,
        }
    
    except subprocess.CalledProcessError as e:
        print(f"❌ Experiment failed: {e}")
        return {
            "success": False,
            "error": str(e),
        }

def main():
    print("\n" + "="*80)
    print("🔬 TTA Configuration Comparison Experiments")
    print("="*80)
    
    # 检查基础配置
    for weight in BASE_CONFIG["weights"]:
        if not Path(weight).exists():
            print(f"❌ Error: Weight file not found: {weight}")
            return
    
    if not Path(BASE_CONFIG["source"]).exists():
        print(f"❌ Error: Test images directory not found: {BASE_CONFIG['source']}")
        return
    
    print(f"\n📊 Base Configuration:")
    print(f"  Models: {len(BASE_CONFIG['weights'])}")
    for w in BASE_CONFIG["weights"]:
        print(f"    - {w}")
    print(f"  Test images: {BASE_CONFIG['source']}")
    
    # 选择要运行的实验
    print(f"\n📋 Available Experiments:")
    for i, (name, config) in enumerate(EXPERIMENTS.items(), 1):
        print(f"  {i}. {name:20s} - {config['desc']}")
    
    print(f"\n⚠️  Note: Running all experiments may take 30-60 minutes")
    response = input("\n🤔 Run all experiments? (y/n): ").strip().lower()
    
    if response != 'y':
        print("❌ Aborted by user")
        return
    
    # 运行所有实验
    results = {}
    
    for exp_name, config in EXPERIMENTS.items():
        result = run_experiment(exp_name, config)
        results[exp_name] = result
        
        # 短暂休息
        time.sleep(2)
    
    # 生成对比报告
    print(f"\n{'='*80}")
    print("📊 Comparison Results")
    print(f"{'='*80}\n")
    
    # 表头
    print(f"{'Experiment':<20} {'Time(s)':<10} {'Detections':<12} {'Avg/Image':<12} {'Avg Conf':<10}")
    print(f"{'-'*80}")
    
    # 每行数据
    for exp_name in EXPERIMENTS.keys():
        result = results.get(exp_name, {})
        
        if result.get("success"):
            stats = result["stats"]
            print(f"{exp_name:<20} "
                  f"{result['elapsed_time']:<10.1f} "
                  f"{stats['total_detections']:<12} "
                  f"{stats['avg_detections_per_image']:<12.2f} "
                  f"{stats['avg_confidence']:<10.3f}")
        else:
            print(f"{exp_name:<20} {'FAILED':<10} {'-':<12} {'-':<12} {'-':<10}")
    
    # 保存详细结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = f"tta_comparison_report_{timestamp}.json"
    
    with open(report_file, 'w') as f:
        json.dump({
            "experiments": EXPERIMENTS,
            "results": results,
            "base_config": BASE_CONFIG,
            "timestamp": timestamp,
        }, f, indent=2)
    
    print(f"\n💾 Detailed report saved to: {report_file}")
    
    # 推荐配置
    print(f"\n{'='*80}")
    print("💡 Recommendations:")
    print(f"{'='*80}")
    print("""
    1️⃣  For daily use: 'multiscale_3' (best speed/accuracy tradeoff)
    2️⃣  For submission: 'full_tta' (recommended)
    3️⃣  For leaderboard: 'ultra_tta' (maximum accuracy)
    
    ⚠️  Consider baseline vs TTA performance gain vs time cost!
    """)
    
    print(f"\n🎉 All experiments complete!")

if __name__ == "__main__":
    main()
