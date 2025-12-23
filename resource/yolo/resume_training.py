#!/usr/bin/env python3
"""
Resume Training Script for YOLOv11/v12
从checkpoint恢复训练，保留优化器状态和学习率调度
"""

import argparse
import sys
from pathlib import Path
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description='Resume YOLO Training from Checkpoint')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint file (.pt)')
    parser.add_argument('--epochs', type=int, required=True,
                        help='Total epochs to train (including already trained)')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size per GPU')
    parser.add_argument('--img', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device, e.g. 0 or 0,1,2,3')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of worker threads for dataloader')
    parser.add_argument('--project', type=str, default='runs/train',
                        help='Project directory')
    parser.add_argument('--name', type=str, default='resume_exp',
                        help='Experiment name')
    parser.add_argument('--cache', action='store_true',
                        help='Cache images for faster training')
    parser.add_argument('--lr0', type=float, default=None,
                        help='Initial learning rate (None=use checkpoint value)')
    parser.add_argument('--lrf', type=float, default=None,
                        help='Final learning rate factor (None=use checkpoint value)')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 检查checkpoint文件
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"❌ Error: Checkpoint file not found: {args.checkpoint}")
        sys.exit(1)
    
    print("=" * 70)
    print("  Resume YOLO Training from Checkpoint")
    print("=" * 70)
    print(f"\n📌 Checkpoint: {args.checkpoint}")
    print(f"🎯 Target Epochs: {args.epochs}")
    print(f"⚙️  Batch Size: {args.batch}")
    print(f"🖼️  Image Size: {args.img}")
    print(f"🔧 Device: {args.device}")
    print(f"👷 Workers: {args.workers}")
    print(f"📂 Save to: {args.project}/{args.name}")
    print()
    
    # 从checkpoint加载模型
    print("🔄 Loading checkpoint...")
    
    # 读取并修改checkpoint
    import torch
    from pathlib import Path
    
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    trained_epochs = ckpt.get('epoch', -1) + 1  # checkpoint保存的是已完成的epoch
    
    print(f"✅ Checkpoint loaded: epoch {trained_epochs}")
    print(f"   Target epochs: {args.epochs}")
    print(f"   Additional epochs to train: {args.epochs - trained_epochs}")
    
    if args.epochs <= trained_epochs:
        print(f"⚠️  Warning: Target epochs ({args.epochs}) <= trained epochs ({trained_epochs})")
        print(f"   No additional training needed.")
        sys.exit(0)
    
    # 🔑 关键：修改checkpoint中的epochs配置，然后保存为临时文件
    if 'train_args' in ckpt and ckpt['train_args'] is not None:
        ckpt['train_args']['epochs'] = args.epochs
        print(f"   Modified checkpoint epochs: {ckpt['train_args'].get('epochs', 'N/A')}")
    
    # 保存修改后的checkpoint
    temp_ckpt = Path(args.checkpoint).parent / f"temp_resume_{Path(args.checkpoint).name}"
    torch.save(ckpt, temp_ckpt)
    print(f"   Temporary checkpoint saved: {temp_ckpt}")
    
    # 从修改后的checkpoint加载
    model = YOLO(str(temp_ckpt))
    
    # 准备训练参数
    train_args = {
        'data': '../data/dataset.yaml',  # 数据配置文件
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.img,
        'device': args.device,
        'workers': args.workers,
        'project': args.project,
        'name': args.name,
        'exist_ok': True,  # 允许使用已有目录（继续训练时需要）
        'pretrained': False,  # 使用checkpoint，不需要预训练
        'optimizer': 'auto',  # 从checkpoint恢复优化器
        'verbose': True,
        'seed': 0,
        'deterministic': True,  # 确保可复现
        'single_cls': False,
        'rect': False,
        'cos_lr': False,
        'close_mosaic': 10,  # 最后10个epoch关闭mosaic
        'resume': True,  # 🔑 使用resume=True保持优化器状态和学习率
        'amp': True,  # 自动混合精度训练
        'fraction': 1.0,
        'profile': False,
        'freeze': None,
        'multi_scale': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'save': True,
        'save_period': 50,  # 每50个epoch保存一次checkpoint
        'cache': args.cache,
        'plots': True,
        'patience': 100,  # 早停耐心值
    }
    
    # 如果指定了学习率参数，覆盖checkpoint中的值
    if args.lr0 is not None:
        train_args['lr0'] = args.lr0
        print(f"🔧 Override initial LR: {args.lr0}")
    
    if args.lrf is not None:
        train_args['lrf'] = args.lrf
        print(f"🔧 Override final LR factor: {args.lrf}")
    
    print("\n🚀 Starting resume training...")
    print("=" * 70)
    print()
    
    # 开始训练
    try:
        results = model.train(**train_args)
        
        # 清理临时checkpoint
        if temp_ckpt.exists():
            temp_ckpt.unlink()
            print(f"\n🗑️  Cleaned up temporary checkpoint: {temp_ckpt}")
        
        print("\n" + "=" * 70)
        print("✅ Resume training completed successfully!")
        print("=" * 70)
        print(f"\n📊 Best model saved to: {args.project}/{args.name}/weights/best.pt")
        print(f"📊 Last checkpoint: {args.project}/{args.name}/weights/last.pt")
        
    except Exception as e:
        # 清理临时checkpoint
        if 'temp_ckpt' in locals() and temp_ckpt.exists():
            temp_ckpt.unlink()
        
        print(f"\n❌ Training failed with error:")
        print(f"   {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
