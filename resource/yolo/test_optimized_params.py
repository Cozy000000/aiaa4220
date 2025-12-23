"""
快速测试优化参数 - 单模型验证
用于快速验证贝叶斯优化参数在yolo12x_sota_v2a模型上的效果
"""
import argparse
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight', type=str, 
                        default='runs/train/yolo12x_sota_v2a/weights/best.pt',
                        help='Model weight path')
    parser.add_argument('--data', type=str, default='data.yaml',
                        help='Data config file')
    parser.add_argument('--conf', type=float, default=0.08,
                        help='Confidence threshold (Bayesian optimized)')
    parser.add_argument('--iou', type=float, default=0.78,
                        help='IoU threshold (Bayesian optimized)')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device')
    parser.add_argument('--augment', action='store_true', default=True,
                        help='Use TTA')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("  🧪 Testing Bayesian Optimized Parameters")
    print("="*70)
    print(f"\n  Model: {args.weight}")
    print(f"  Confidence: {args.conf} (optimized)")
    print(f"  IoU: {args.iou} (optimized)")
    print(f"  TTA: {'✅ Enabled' if args.augment else '❌ Disabled'}")
    print()
    
    # 加载模型
    model = YOLO(args.weight)
    
    # 验证 - 使用优化参数
    print("🚀 Running validation with optimized parameters...")
    results = model.val(
        data=args.data,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        augment=args.augment,
        verbose=True
    )
    
    # 输出结果
    print("\n" + "="*70)
    print("  📊 Validation Results")
    print("="*70)
    
    # 整体指标
    metrics = results.box
    print(f"\n  Overall Metrics:")
    print(f"    mAP@0.5:     {metrics.map50:.4f}")
    print(f"    mAP@0.5:0.95: {metrics.map:.4f}")
    print(f"    Precision:   {metrics.mp:.4f}")
    print(f"    Recall:      {metrics.mr:.4f}")
    
    # 类别指标
    class_names = [
        'pillow', 'box', 'book', 'bottle', 'chair',
        'mug', 'door', 'shelf', 'plate', 'sofa'
    ]
    
    print(f"\n  Per-Class mAP@0.5:0.95:")
    for i, (name, map_val) in enumerate(zip(class_names, metrics.maps)):
        indicator = ""
        if name in ['box', 'bottle']:
            indicator = " 🔍 (target class)"
        print(f"    {name:8s}: {map_val:.4f}{indicator}")
    
    print("\n" + "="*70)
    print("  ✅ Test Complete!")
    print("="*70)
    print(f"\n  💡 Comparison with baseline:")
    print(f"     Baseline (conf=0.25, iou=0.55): mAP@0.5=0.990, mAP@0.5:0.95=0.917")
    print(f"     Optimized (conf={args.conf}, iou={args.iou}): mAP@0.5={metrics.map50:.3f}, mAP@0.5:0.95={metrics.map:.3f}")
    
    if metrics.map > 0.917:
        print(f"     🎉 Improvement: +{(metrics.map - 0.917)*100:.2f}%")
    else:
        print(f"     📉 Change: {(metrics.map - 0.917)*100:.2f}%")
    
    print()

if __name__ == '__main__':
    main()
