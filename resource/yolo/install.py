"""
安装脚本 - 安装YOLOv11所需的所有依赖
"""
import subprocess
import sys

def install_package(package):
    """安装Python包"""
    print(f"📦 Installing {package}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package, "-q"])
    print(f"✅ {package} installed")

def main():
    print("\n" + "="*70)
    print("  YOLOv11 Environment Setup")
    print("="*70 + "\n")
    
    packages = [
        "ultralytics",  # YOLOv11
        "opencv-python",  # 图像处理
        "tqdm",  # 进度条
        "pandas",  # 数据处理
        "matplotlib",  # 可视化
        "seaborn",  # 高级可视化
    ]
    
    print("Installing required packages...\n")
    
    for pkg in packages:
        try:
            install_package(pkg)
        except Exception as e:
            print(f"❌ Failed to install {pkg}: {e}")
    
    print("\n" + "="*70)
    print("  ✅ Setup Complete!")
    print("="*70)
    
    # 验证安装
    print("\n🔍 Verifying installation...")
    try:
        from ultralytics import YOLO
        import cv2
        import tqdm
        print("✅ All packages installed successfully!")
        
        # 显示YOLO版本
        print(f"\n📦 Package versions:")
        import ultralytics
        print(f"  ultralytics: {ultralytics.__version__}")
        print(f"  opencv-python: {cv2.__version__}")
        
    except ImportError as e:
        print(f"⚠️  Warning: {e}")
    
    print("\n💡 Next steps:")
    print("  1. python prepare_data.py   # Prepare dataset")
    print("  2. python train.py           # Train model")
    print("  3. python predict.py         # Generate predictions")
    print("\n")

if __name__ == '__main__':
    main()
