"""
实时监控训练进度
显示关键指标趋势，特别关注定位损失
"""
import time
from pathlib import Path
import sys

def monitor_training(project_name, check_interval=30):
    """监控训练进度"""
    results_path = Path(f'runs/train/{project_name}/results.csv')
    
    print(f"\n{'='*80}")
    print(f"  📊 Training Monitor - {project_name}")
    print(f"{'='*80}\n")
    print(f"Watching: {results_path}")
    print(f"Update interval: {check_interval}s\n")
    
    last_epoch = -1
    
    try:
        while True:
            if not results_path.exists():
                print(f"⏳ Waiting for training to start...", end='\r')
                time.sleep(check_interval)
                continue
            
            # 读取结果
            import pandas as pd
            df = pd.read_csv(results_path)
            
            current_epoch = len(df) - 1
            
            if current_epoch > last_epoch:
                last_epoch = current_epoch
                
                # 获取最新数据
                latest = df.iloc[-1]
                
                # 清屏并显示
                print(f"\n{'='*80}")
                print(f"  Epoch {current_epoch + 1}")
                print(f"{'='*80}")
                
                # 损失
                print(f"\n📉 Losses:")
                print(f"  Box Loss:   {latest['train/box_loss']:.4f}")
                print(f"  Class Loss: {latest['train/cls_loss']:.4f}")
                print(f"  DFL Loss:   {latest['train/dfl_loss']:.4f}")
                
                # 验证指标
                print(f"\n📊 Validation Metrics:")
                print(f"  mAP@0.5:      {latest['metrics/mAP50(B)']:.4f}")
                print(f"  mAP@0.5:0.95: {latest['metrics/mAP50-95(B)']:.4f}")
                print(f"  Precision:    {latest['metrics/precision(B)']:.4f}")
                print(f"  Recall:       {latest['metrics/recall(B)']:.4f}")
                
                # 目标进度
                target_map = 0.87
                current_map = latest['metrics/mAP50-95(B)']
                progress = (current_map / target_map) * 100
                
                print(f"\n🎯 Target Progress:")
                print(f"  Current: {current_map:.4f}")
                print(f"  Target:  {target_map:.4f}")
                print(f"  Progress: {progress:.1f}% ", end='')
                
                if current_map >= target_map:
                    print("✅ TARGET ACHIEVED!")
                else:
                    gap = target_map - current_map
                    print(f"(gap: {gap:.4f})")
                
                # 趋势分析（如果有足够数据）
                if len(df) >= 10:
                    recent = df.tail(10)
                    map_trend = recent['metrics/mAP50-95(B)'].diff().mean()
                    box_trend = recent['train/box_loss'].diff().mean()
                    
                    print(f"\n📈 Recent Trend (last 10 epochs):")
                    print(f"  mAP trend: {map_trend:+.6f}/epoch ", end='')
                    if map_trend > 0:
                        print("↑ Improving")
                    else:
                        print("↓ Declining")
                    
                    print(f"  Box loss trend: {box_trend:+.6f}/epoch ", end='')
                    if box_trend < 0:
                        print("↓ Improving")
                    else:
                        print("↑ Worsening")
                
                # 最佳记录
                best_epoch = df['metrics/mAP50-95(B)'].idxmax()
                best_map = df.loc[best_epoch, 'metrics/mAP50-95(B)']
                
                print(f"\n🏆 Best So Far:")
                print(f"  Epoch: {best_epoch + 1}")
                print(f"  mAP@0.5:0.95: {best_map:.4f}")
                
                print(f"\n⏰ Last update: {time.strftime('%H:%M:%S')}")
                print(f"{'='*80}")
            
            time.sleep(check_interval)
            
    except KeyboardInterrupt:
        print("\n\n👋 Monitoring stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Monitor YOLO training progress')
    parser.add_argument('--project', type=str, default='yolo12x_sota_v2',
                        help='Project name to monitor')
    parser.add_argument('--interval', type=int, default=30,
                        help='Check interval in seconds')
    
    args = parser.parse_args()
    
    monitor_training(args.project, args.interval)
