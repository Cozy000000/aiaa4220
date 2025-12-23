"""
YOLOv11 超参数优化脚本
使用 scikit-optimize 的贝叶斯优化器搜索最佳超参数
支持多GPU并行训练和分布式评估
"""
import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from ultralytics import YOLO
from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args
import sqlite3
import warnings
warnings.filterwarnings('ignore')

# 定义超参数搜索空间
search_space = [
    Integer(640, 1024, name='img'),              # 图像尺寸: 640-1024
    Real(0.0, 0.1, name='hsv_h'),                # HSV-Hue: 0.0-0.1
    Real(0.3, 1.0, name='hsv_s'),                # HSV-Saturation: 0.3-1.0
    Real(0.0, 0.8, name='hsv_v'),                # HSV-Value: 0.0-0.8
    Real(0.0, 30.0, name='degrees'),             # 旋转角度: 0-30度
    Real(0.0, 0.3, name='translate'),            # 平移: 0.0-0.3
    Real(0.0, 1.0, name='scale'),                # 缩放: 0.0-1.0
    Real(0.0, 1.0, name='mosaic'),               # Mosaic概率: 0.0-1.0
    Real(0.0, 0.3, name='mixup'),                # Mixup概率: 0.0-0.3
]

class HyperparameterOptimizer:
    """YOLOv11 超参数优化器"""
    
    def __init__(self, args):
        self.args = args
        self.trial_count = 0
        self.best_map = 0.0
        self.results_history = []
        
        # 创建结果保存目录
        self.save_dir = Path(args.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # 结果文件
        self.results_file = self.save_dir / 'optimization_results.json'
        self.best_params_file = self.save_dir / 'best_params.json'
        self.db_file = self.save_dir / 'optimization_results.db'
        
        # 初始化SQLite数据库
        self.init_database()
        
        # 加载历史结果(如果存在)
        self.load_history()
        
        print("\n" + "="*80)
        print("  YOLOv11 超参数优化 - 贝叶斯优化")
        print("="*80)
        print(f"\n📊 优化配置:")
        print(f"  模型: {args.model}")
        print(f"  数据: {args.data}")
        print(f"  训练轮数: {args.epochs} (Warmup使用默认: 3 epochs)")
        print(f"  批次大小: {args.batch}")
        print(f"  优化试验次数: {args.n_trials}")
        print(f"  设备: {args.device}")
        print(f"  Early Stopping: patience={args.patience}")
        print(f"  模型保存: 否 (仅记录mAP指标)")
        print(f"  结果保存至: {self.save_dir}")
        if args.epochs < 20:
            print(f"\n  ⚠️  警告: epochs={args.epochs}可能太短，建议至少30")
            print(f"      默认warmup=3会占{3/args.epochs*100:.1f}%训练时间")
        print(f"\n🔍 搜索空间:")
        print(f"  图像尺寸: 640-1024")
        print(f"  HSV-H: 0.0-0.1")
        print(f"  HSV-S: 0.3-1.0")
        print(f"  HSV-V: 0.0-0.8")
        print(f"  旋转角度: 0-30°")
        print(f"  平移: 0.0-0.3")
        print(f"  缩放: 0.0-1.0")
        print(f"  Mosaic: 0.0-1.0")
        print(f"  Mixup: 0.0-0.3")
        print("="*80 + "\n")
    
    def init_database(self):
        """初始化SQLite数据库"""
        conn = sqlite3.connect(str(self.db_file))
        cursor = conn.cursor()
        
        # 创建试验表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trials (
                trial_id INTEGER PRIMARY KEY,
                timestamp TEXT,
                img INTEGER,
                hsv_h REAL,
                hsv_s REAL,
                hsv_v REAL,
                degrees REAL,
                translate REAL,
                scale REAL,
                mosaic REAL,
                mixup REAL,
                mAP50 REAL,
                mAP50_95 REAL,
                status TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        print(f"📊 SQLite数据库: {self.db_file}")
    
    def save_to_database(self, params, map50, map50_95, status='success'):
        """保存结果到SQLite数据库"""
        conn = sqlite3.connect(str(self.db_file))
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO trials 
            (trial_id, timestamp, img, hsv_h, hsv_s, hsv_v, degrees, translate, 
             scale, mosaic, mixup, mAP50, mAP50_95, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            self.trial_count,
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            params['img'],
            params['hsv_h'],
            params['hsv_s'],
            params['hsv_v'],
            params['degrees'],
            params['translate'],
            params['scale'],
            params['mosaic'],
            params['mixup'],
            map50,
            map50_95,
            status
        ))
        
        conn.commit()
        conn.close()
    
    def load_history(self):
        """加载历史优化结果"""
        if self.results_file.exists():
            with open(self.results_file, 'r') as f:
                data = json.load(f)
                self.results_history = data.get('trials', [])
                self.trial_count = len(self.results_history)
                if self.results_history:
                    self.best_map = max([r['mAP50'] for r in self.results_history])
                print(f"📂 加载了 {self.trial_count} 个历史试验记录")
                print(f"   当前最佳 mAP@0.5: {self.best_map:.4f}\n")
    
    def save_results(self, params, metrics):
        """保存单次试验结果"""
        map50 = metrics.get('metrics/mAP50(B)', 0.0)
        map50_95 = metrics.get('metrics/mAP50-95(B)', 0.0)
        
        result = {
            'trial': self.trial_count,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'parameters': params,
            'metrics': metrics,
            'mAP50': map50,
            'mAP50-95': map50_95,
        }
        
        self.results_history.append(result)
        
        # 保存到SQLite数据库
        self.save_to_database(params, map50, map50_95, 'success')
        
        # 保存所有结果到JSON
        with open(self.results_file, 'w') as f:
            json.dump({
                'trials': self.results_history,
                'total_trials': len(self.results_history),
                'best_trial': max(self.results_history, key=lambda x: x['mAP50'])
            }, f, indent=2)
        
        # 如果是最佳结果,单独保存
        if map50 > self.best_map:
            self.best_map = map50
            with open(self.best_params_file, 'w') as f:
                json.dump({
                    'trial': self.trial_count,
                    'mAP50': map50,
                    'mAP50-95': map50_95,
                    'parameters': params,
                    'timestamp': result['timestamp']
                }, f, indent=2)
            print(f"\n🏆 新的最佳结果! mAP@0.5: {map50:.4f}")
    
    def objective_function(self, params_list):
        """
        目标函数: 训练模型并返回负的mAP(因为要最小化)
        
        Args:
            params_list: 超参数列表 [img, hsv_h, hsv_s, hsv_v, degrees, translate, scale, mosaic, mixup]
        
        Returns:
            negative_map: 负的mAP@0.5 (用于最小化)
        """
        self.trial_count += 1
        
        # 解析参数
        img, hsv_h, hsv_s, hsv_v, degrees, translate, scale, mosaic, mixup = params_list
        
        # 图像尺寸取32的倍数
        img = int(img // 32 * 32)
        
        params_dict = {
            'img': img,
            'hsv_h': float(hsv_h),
            'hsv_s': float(hsv_s),
            'hsv_v': float(hsv_v),
            'degrees': float(degrees),
            'translate': float(translate),
            'scale': float(scale),
            'mosaic': float(mosaic),
            'mixup': float(mixup),
        }
        
        print("\n" + "="*80)
        print(f"  试验 {self.trial_count}/{self.args.n_trials}")
        print("="*80)
        print(f"📋 当前参数:")
        for key, value in params_dict.items():
            print(f"  {key:12s}: {value}")
        print("="*80 + "\n")
        
        try:
            # 加载模型
            model = YOLO(self.args.model)
            
            # 训练参数
            train_args = {
                'data': self.args.data,
                'epochs': self.args.epochs,
                'batch': self.args.batch,
                'imgsz': img,
                'device': self.args.device,
                'workers': self.args.workers,
                'optimizer': self.args.optimizer,
                'lr0': self.args.lr0,
                'lrf': self.args.lrf,
                'momentum': self.args.momentum,
                'weight_decay': self.args.weight_decay,
                # warmup使用YOLO默认值 (warmup_epochs=3.0)
                'hsv_h': hsv_h,
                'hsv_s': hsv_s,
                'hsv_v': hsv_v,
                'degrees': degrees,
                'translate': translate,
                'scale': scale,
                'mosaic': mosaic,
                'mixup': mixup,
                'project': str(self.save_dir / 'trials'),
                'name': f'trial_{self.trial_count}',
                'patience': self.args.patience,
                'save': False,  # 不保存任何模型权重
                'cache': self.args.cache,
                'exist_ok': True,
                'pretrained': True,
                'verbose': False,  # 减少输出
                'plots': False,  # 不生成图表以节省时间
            }
            
            # 训练模型
            print("🚀 开始训练...")
            results = model.train(**train_args)
            
            # 获取验证集最佳指标
            metrics = results.results_dict
            map50 = metrics.get('metrics/mAP50(B)', 0.0)
            map50_95 = metrics.get('metrics/mAP50-95(B)', 0.0)
            
            print(f"\n✅ 训练完成!")
            print(f"   mAP@0.5: {map50:.4f}")
            print(f"   mAP@0.5:0.95: {map50_95:.4f}")
            
            # 保存结果
            self.save_results(params_dict, metrics)
            
            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 返回负的mAP(因为优化器是最小化)
            return -map50
            
        except Exception as e:
            print(f"\n❌ 试验 {self.trial_count} 失败: {e}")
            # 保存失败记录到数据库
            self.save_to_database(params_dict, 0.0, 0.0, f'failed: {str(e)[:100]}')
            # 返回一个很差的值
            return 0.0
    
    def optimize(self):
        """执行贝叶斯优化"""
        print("\n🔍 开始贝叶斯优化...\n")
        
        # 使用 gp_minimize 进行贝叶斯优化
        result = gp_minimize(
            func=self.objective_function,           # 目标函数
            dimensions=search_space,                 # 搜索空间
            n_calls=self.args.n_trials,             # 总试验次数
            n_initial_points=self.args.n_initial,   # 初始随机采样点
            acq_func='EI',                          # 采集函数: Expected Improvement
            random_state=self.args.seed,            # 随机种子
            verbose=True,                           # 显示进度
            n_jobs=1,                               # 串行执行(每个trial内部可多GPU)
        )
        
        # 提取最佳参数
        best_params = {
            'img': int(result.x[0] // 32 * 32),
            'hsv_h': float(result.x[1]),
            'hsv_s': float(result.x[2]),
            'hsv_v': float(result.x[3]),
            'degrees': float(result.x[4]),
            'translate': float(result.x[5]),
            'scale': float(result.x[6]),
            'mosaic': float(result.x[7]),
            'mixup': float(result.x[8]),
        }
        
        best_score = -result.fun  # 转回正值
        
        # 打印最终结果
        print("\n" + "="*80)
        print("  🎉 优化完成!")
        print("="*80)
        print(f"\n🏆 最佳结果:")
        print(f"   mAP@0.5: {best_score:.4f}")
        print(f"\n📋 最佳参数:")
        for key, value in best_params.items():
            print(f"   {key:12s}: {value}")
        
        print(f"\n📁 结果已保存至:")
        print(f"   {self.results_file}")
        print(f"   {self.best_params_file}")
        
        print(f"\n💡 使用最佳参数训练完整模型:")
        cmd_parts = [
            f"python train.py",
            f"--model {self.args.model}",
            f"--data {self.args.data}",
            f"--epochs {self.args.epochs * 2}",  # 建议用更多轮数
            f"--img {best_params['img']}",
            f"--hsv-h {best_params['hsv_h']:.4f}",
            f"--hsv-s {best_params['hsv_s']:.4f}",
            f"--hsv-v {best_params['hsv_v']:.4f}",
            f"--degrees {best_params['degrees']:.2f}",
            f"--translate {best_params['translate']:.3f}",
            f"--scale {best_params['scale']:.3f}",
            f"--mosaic {best_params['mosaic']:.3f}",
            f"--mixup {best_params['mixup']:.3f}",
        ]
        print(f"   {' '.join(cmd_parts)}")
        print("="*80 + "\n")
        
        return result, best_params


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLOv11 Hyperparameter Optimization')
    
    # 模型和数据
    parser.add_argument('--model', type=str, default='yolov11m.pt',
                        help='YOLO model variant')
    parser.add_argument('--data', type=str, default='../data/dataset.yaml',
                        help='Path to dataset.yaml')
    
    # 优化参数
    parser.add_argument('--n-trials', type=int, default=50,
                        help='Number of optimization trials')
    parser.add_argument('--n-initial', type=int, default=10,
                        help='Number of initial random trials')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs per trial (建议30-50)')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of dataloader workers')
    
    # 固定的训练参数
    parser.add_argument('--optimizer', type=str, default='auto',
                        help='Optimizer type')
    parser.add_argument('--lr0', type=float, default=0.01,
                        help='Initial learning rate')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='Final learning rate')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                        help='Optimizer weight decay')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')
    parser.add_argument('--cache', action='store_true',
                        help='Cache images for faster training')
    
    # 保存路径
    parser.add_argument('--save-dir', type=str, default='runs/optimization',
                        help='Directory to save optimization results')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 检查依赖
    try:
        import skopt
        print(f"✅ scikit-optimize version: {skopt.__version__}")
    except ImportError:
        print("❌ 请先安装 scikit-optimize:")
        print("   pip install scikit-optimize")
        return
    
    # 检查CUDA
    if args.device != 'cpu':
        if not torch.cuda.is_available():
            print("⚠️  CUDA not available, using CPU")
            args.device = 'cpu'
        else:
            # 支持多GPU
            if ',' in args.device:
                gpu_ids = [int(x) for x in args.device.split(',')]
                print(f"✅ 使用多GPU: {gpu_ids}")
                for gpu_id in gpu_ids:
                    print(f"   GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
            else:
                print(f"✅ 使用单GPU: {torch.cuda.get_device_name(int(args.device))}")
    
    # 检查数据文件
    if not Path(args.data).exists():
        print(f"\n❌ 数据配置文件不存在: {args.data}")
        print("   请先运行: python prepare_data.py")
        return
    
    # 创建优化器并运行
    optimizer = HyperparameterOptimizer(args)
    
    try:
        result, best_params = optimizer.optimize()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  优化被用户中断")
        print(f"   已完成 {optimizer.trial_count} 个试验")
        print(f"   结果已保存至: {optimizer.save_dir}")
        
    except Exception as e:
        print(f"\n\n❌ 优化过程出错: {e}")
        raise


if __name__ == '__main__':
    main()
