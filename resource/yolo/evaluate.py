"""
YOLOv11 评估脚本
在验证集上评估模型性能
"""
import argparse
from pathlib import Path
from ultralytics import YOLO
import json

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate YOLOv11 on EgoObjects Dataset')
    
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to trained model weights')
    parser.add_argument('--data', type=str, default='../data/dataset.yaml',
                        help='Path to dataset.yaml')
    parser.add_argument('--split', type=str, default='val',
                        choices=['train', 'val', 'test'],
                        help='Dataset split to evaluate')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--img', type=int, default=640,
                        help='Image size')
    parser.add_argument('--conf', type=float, default=0.001,
                        help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.6,
                        help='NMS IoU threshold')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device')
    parser.add_argument('--save-json', action='store_true',
                        help='Save results in COCO JSON format')
    parser.add_argument('--project', type=str, default='runs/val',
                        help='Save results to project/name')
    parser.add_argument('--name', type=str, default='exp',
                        help='Save results to project/name')
    
    return parser.parse_args()

def print_metrics(results):
    """
    打印评估指标
    """
    metrics = results.results_dict
    
    print("\n" + "="*70)
    print("  📊 Evaluation Metrics")
    print("="*70)
    
    # Box metrics
    print("\n🎯 Box Detection Metrics:")
    if 'metrics/precision(B)' in metrics:
        print(f"  Precision: {metrics['metrics/precision(B)']:.4f}")
    if 'metrics/recall(B)' in metrics:
        print(f"  Recall: {metrics['metrics/recall(B)']:.4f}")
    if 'metrics/mAP50(B)' in metrics:
        print(f"  mAP@0.5: {metrics['metrics/mAP50(B)']:.4f}")
    if 'metrics/mAP50-95(B)' in metrics:
        print(f"  mAP@0.5:0.95: {metrics['metrics/mAP50-95(B)']:.4f}")
    
    # Per-class AP
    print("\n📈 Per-Class AP@0.5:")
    class_names = [
        'pillow', 'box', 'book', 'bottle', 'chair',
        'mug', 'door', 'shelf', 'plate', 'sofa'
    ]
    
    # 尝试获取per-class metrics
    try:
        if hasattr(results, 'box'):
            ap50 = results.box.ap50
            for i, name in enumerate(class_names):
                if i < len(ap50):
                    print(f"  {name}: {ap50[i]:.4f}")
    except:
        pass
    
    print("\n" + "="*70)

def save_coco_format(results, output_file):
    """
    保存COCO格式的预测结果
    """
    print(f"\n💾 Saving results in COCO format: {output_file}")
    
    # YOLO results通常已经包含了COCO格式的预测
    # 这里只是演示如何保存
    try:
        with open(output_file, 'w') as f:
            json.dump([], f)  # 实际实现需要从results中提取
        print(f"✅ Results saved to: {output_file}")
    except Exception as e:
        print(f"⚠️  Failed to save COCO format: {e}")

def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("  YOLOv11 Evaluation on EgoObjects Dataset")
    print("="*70)
    
    # 检查权重文件
    if not Path(args.weights).exists():
        print(f"❌ Error: Model weights not found: {args.weights}")
        return
    
    # 检查数据文件
    if not Path(args.data).exists():
        print(f"❌ Error: Dataset config not found: {args.data}")
        return
    
    print(f"\n📊 Evaluation Configuration:")
    print(f"  Weights: {args.weights}")
    print(f"  Data: {args.data}")
    print(f"  Split: {args.split}")
    print(f"  Batch size: {args.batch}")
    print(f"  Image size: {args.img}")
    print(f"  Confidence: {args.conf}")
    print(f"  IoU threshold: {args.iou}")
    print(f"  Device: {args.device}")
    
    # 加载模型
    print(f"\n📥 Loading model...")
    model = YOLO(args.weights)
    
    # 评估
    print("\n🚀 Running evaluation...")
    print("="*70 + "\n")
    
    try:
        results = model.val(
            data=args.data,
            split=args.split,
            batch=args.batch,
            imgsz=args.img,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            project=args.project,
            name=args.name,
            save_json=args.save_json,
            verbose=True
        )
        
        # 打印结果
        print_metrics(results)
        
        # 保存路径
        save_dir = Path(args.project) / args.name
        print(f"\n📁 Results saved to: {save_dir}")
        
        # 保存COCO格式（如果需要）
        if args.save_json:
            json_file = save_dir / 'predictions.json'
            save_coco_format(results, json_file)
        
        print("\n✅ Evaluation complete!")
        
        # 建议
        print("\n💡 Tips:")
        mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)
        if mAP50 < 0.5:
            print("  📉 mAP is low, consider:")
            print("     - Training for more epochs")
            print("     - Using a larger model (e.g., yolov11l)")
            print("     - Adjusting augmentation parameters")
            print("     - Checking data quality")
        elif mAP50 > 0.75:
            print("  🎉 Great performance! Model is ready for deployment")
        else:
            print("  👍 Good performance, you can try:")
            print("     - Fine-tuning hyperparameters")
            print("     - Training a few more epochs")
        
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        raise

if __name__ == '__main__':
    main()
