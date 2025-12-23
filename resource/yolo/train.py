"""
YOLOv11/v12 训练脚本
支持自定义参数和断点续训
支持YOLOv11和YOLOv12所有模型
"""
import argparse
from pathlib import Path
from ultralytics import YOLO
import torch

def parse_args():
    parser = argparse.ArgumentParser(description='Train YOLOv11/v12 on EgoObjects Dataset')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='yolov11m.pt',
                        choices=['yolov11n.pt', 'yolov11s.pt', 'yolov11m.pt', 
                                'yolov11l.pt', 'yolov11x.pt',
                                'yolov12n.pt', 'yolov12s.pt', 'yolov12m.pt',
                                'yolov12l.pt', 'yolov12x.pt'],
                        help='YOLO model variant (v11 or v12)')
    
    # 数据参数
    parser.add_argument('--data', type=str, default='../data/dataset.yaml',
                        help='Path to dataset.yaml')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--img', type=int, default=640,
                        help='Image size (pixels)')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of dataloader workers')
    
    # 优化参数
    parser.add_argument('--optimizer', type=str, default='auto',
                        choices=['SGD', 'Adam', 'AdamW', 'auto'],
                        help='Optimizer type')
    parser.add_argument('--lr0', type=float, default=0.01,
                        help='Initial learning rate')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='Final learning rate (lr0 * lrf)')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD momentum/Adam beta1')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                        help='Optimizer weight decay')
    
    # 增强参数
    parser.add_argument('--hsv-h', type=float, default=0.015,
                        help='Image HSV-Hue augmentation (fraction)')
    parser.add_argument('--hsv-s', type=float, default=0.7,
                        help='Image HSV-Saturation augmentation (fraction)')
    parser.add_argument('--hsv-v', type=float, default=0.4,
                        help='Image HSV-Value augmentation (fraction)')
    parser.add_argument('--degrees', type=float, default=0.0,
                        help='Image rotation (+/- deg)')
    parser.add_argument('--translate', type=float, default=0.1,
                        help='Image translation (+/- fraction)')
    parser.add_argument('--scale', type=float, default=0.5,
                        help='Image scale (+/- gain)')
    parser.add_argument('--mosaic', type=float, default=1.0,
                        help='Image mosaic (probability)')
    parser.add_argument('--mixup', type=float, default=0.0,
                        help='Image mixup (probability)')
    
    # 其他参数
    parser.add_argument('--project', type=str, default='runs/train',
                        help='Save results to project/name')
    parser.add_argument('--name', type=str, default='exp',
                        help='Save results to project/name')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume training from checkpoint')
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience (epochs)')
    parser.add_argument('--save-period', type=int, default=50,
                        help='Save checkpoint every x epochs')
    parser.add_argument('--cache', action='store_true',
                        help='Cache images for faster training')
    parser.add_argument('--freeze', type=int, default=None,
                        help='Freeze first n layers')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("  YOLOv11 Training on EgoObjects Dataset")
    print("="*70)
    
    # 检查CUDA
    if args.device != 'cpu':
        if not torch.cuda.is_available():
            print("⚠️  CUDA not available, using CPU")
            args.device = 'cpu'
        else:
            print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
    
    # 检查数据文件
    if not Path(args.data).exists():
        print(f"\n❌ Error: Dataset config not found: {args.data}")
        print("Please run: python prepare_data.py first!")
        return
    
    print(f"\n📊 Training Configuration:")
    print(f"  Model: {args.model}")
    print(f"  Data: {args.data}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch}")
    print(f"  Image size: {args.img}x{args.img}")
    print(f"  Device: {args.device}")
    print(f"  Workers: {args.workers}")
    print(f"  Initial LR: {args.lr0}")
    print(f"  Optimizer: {args.optimizer}")
    print(f"  Save to: {args.project}/{args.name}")
    
    # 加载模型
    print(f"\n📥 Loading model: {args.model}")
    if args.resume:
        print(f"  Resuming from: {args.resume}")
        model = YOLO(args.resume)
    else:
        model = YOLO(args.model)  # 自动下载预训练权重
    
    # 训练参数
    train_args = {
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.img,
        'device': args.device,
        'workers': args.workers,
        'optimizer': args.optimizer,
        'lr0': args.lr0,
        'lrf': args.lrf,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'hsv_h': args.hsv_h,
        'hsv_s': args.hsv_s,
        'hsv_v': args.hsv_v,
        'degrees': args.degrees,
        'translate': args.translate,
        'scale': args.scale,
        'mosaic': args.mosaic,
        'mixup': args.mixup,
        'project': args.project,
        'name': args.name,
        'patience': args.patience,
        'save_period': args.save_period,
        'cache': args.cache,
        'exist_ok': True,  # 允许覆盖已存在的项目
        'pretrained': True,  # 使用预训练权重
        'verbose': True,  # 详细输出
    }
    
    if args.freeze is not None:
        train_args['freeze'] = args.freeze
    
    # 开始训练
    print("\n" + "="*70)
    print("  🚀 Starting Training...")
    print("="*70 + "\n")
    
    try:
        results = model.train(**train_args)
        
        print("\n" + "="*70)
        print("  ✅ Training Complete!")
        print("="*70)
        
        # 显示结果
        print(f"\n📁 Results saved to: {results.save_dir}")
        print(f"\n📊 Best Model Performance:")
        print(f"  mAP@0.5: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"  mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
        
        best_model = Path(results.save_dir) / 'weights' / 'best.pt'
        print(f"\n🏆 Best model: {best_model}")
        print(f"📝 Last model: {Path(results.save_dir) / 'weights' / 'last.pt'}")
        
        print("\n💡 Next steps:")
        print(f"  1. Validate: python predict.py --weights {best_model} --source ../data/images/val")
        print(f"  2. Predict test set: python predict.py --weights {best_model}")
        print(f"  3. Evaluate: python evaluate.py --weights {best_model}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print("To resume training, run:")
        print(f"  python train.py --resume {args.project}/{args.name}/weights/last.pt")
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        raise

if __name__ == '__main__':
    main()
