"""
类别特定阈值网格搜索
用于找到box和bottle的最佳置信度阈值组合
"""
import subprocess
import json
from pathlib import Path
from itertools import product
import pandas as pd

def run_ensemble(box_conf, bottle_conf, default_conf=0.28, output_suffix=""):
    """运行集成预测并返回统计信息"""
    
    output_file = f"test.bbox.grid_{output_suffix}.json"
    
    cmd = [
        "python", "ensemble_predict_optimized.py",
        "--weights",
        "runs/train/yolo12x_sota_v2a/weights/best.pt",
        "--source", "../data/images/test",
        "--conf", "0.08",
        "--iou", "0.78",
        "--box-conf", str(box_conf),
        "--bottle-conf", str(bottle_conf),
        "--default-conf", str(default_conf),
        "--augment",
        "--output", output_file
    ]
    
    print(f"\n{'='*70}")
    print(f"Testing: box_conf={box_conf}, bottle_conf={bottle_conf}")
    print(f"{'='*70}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        
        # 解析输出获取统计
        output_lines = result.stdout.split('\n')
        stats = {
            'box_conf': box_conf,
            'bottle_conf': bottle_conf,
            'default_conf': default_conf,
            'total_detections': 0,
            'box_kept': 0,
            'bottle_kept': 0,
            'box_filtered': 0,
            'bottle_filtered': 0
        }
        
        for line in output_lines:
            if 'Total detections (after filter):' in line:
                stats['total_detections'] = int(line.split(':')[1].strip())
            elif 'box' in line and 'filtered' in line:
                # 解析类似 "  box     : 567  🔍 (filtered 123/690, 17.8%)"
                parts = line.split('(filtered')[1].split('/')[0].strip()
                stats['box_filtered'] = int(parts)
                kept = int(line.split(':')[1].split('🔍')[0].strip())
                stats['box_kept'] = kept
            elif 'bottle' in line and 'filtered' in line:
                parts = line.split('(filtered')[1].split('/')[0].strip()
                stats['bottle_filtered'] = int(parts)
                kept = int(line.split(':')[1].split('🔍')[0].strip())
                stats['bottle_kept'] = kept
        
        return stats
        
    except subprocess.TimeoutExpired:
        print("⚠️ Timeout!")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def main():
    print("\n" + "="*70)
    print("  🔍 Grid Search for Class-Specific Thresholds")
    print("="*70)
    print("\n  Searching for optimal box and bottle confidence thresholds")
    print("  to minimize false positives while maintaining recall\n")
    
    # 定义搜索网格
    box_confs = [0.30, 0.35, 0.40, 0.45]
    bottle_confs = [0.30, 0.35, 0.40, 0.45]
    
    print(f"  Grid:")
    print(f"    box_conf: {box_confs}")
    print(f"    bottle_conf: {bottle_confs}")
    print(f"    Total combinations: {len(box_confs) * len(bottle_confs)}")
    print()
    
    results = []
    
    for i, (box_conf, bottle_conf) in enumerate(product(box_confs, bottle_confs), 1):
        print(f"\n[{i}/{len(box_confs)*len(bottle_confs)}] ", end="")
        
        stats = run_ensemble(
            box_conf=box_conf,
            bottle_conf=bottle_conf,
            output_suffix=f"box{box_conf}_bottle{bottle_conf}"
        )
        
        if stats:
            results.append(stats)
            
            # 计算过滤率
            box_total = stats['box_kept'] + stats['box_filtered']
            bottle_total = stats['bottle_kept'] + stats['bottle_filtered']
            box_filter_rate = (stats['box_filtered'] / box_total * 100) if box_total > 0 else 0
            bottle_filter_rate = (stats['bottle_filtered'] / bottle_total * 100) if bottle_total > 0 else 0
            
            print(f"  ✅ Total: {stats['total_detections']}")
            print(f"     Box: {stats['box_kept']} kept, {stats['box_filtered']} filtered ({box_filter_rate:.1f}%)")
            print(f"     Bottle: {stats['bottle_kept']} kept, {stats['bottle_filtered']} filtered ({bottle_filter_rate:.1f}%)")
    
    # 保存结果
    if results:
        df = pd.DataFrame(results)
        
        # 计算派生指标
        df['box_filter_rate'] = df['box_filtered'] / (df['box_kept'] + df['box_filtered']) * 100
        df['bottle_filter_rate'] = df['bottle_filtered'] / (df['bottle_kept'] + df['bottle_filtered']) * 100
        df['avg_filter_rate'] = (df['box_filter_rate'] + df['bottle_filter_rate']) / 2
        
        # 保存CSV
        output_csv = 'grid_search_results.csv'
        df.to_csv(output_csv, index=False)
        
        print("\n" + "="*70)
        print("  📊 Grid Search Results")
        print("="*70)
        print(f"\n{df.to_string()}")
        
        # 找出推荐配置
        print("\n" + "="*70)
        print("  🎯 Recommended Configurations")
        print("="*70)
        
        # 按总检测数排序（希望适中）
        median_detections = df['total_detections'].median()
        df['det_diff'] = abs(df['total_detections'] - median_detections)
        
        # 推荐1: 最接近中位数且过滤率适中（15-25%）
        mask = (df['avg_filter_rate'] >= 15) & (df['avg_filter_rate'] <= 25)
        if mask.any():
            best_balanced = df[mask].nsmallest(1, 'det_diff').iloc[0]
            print(f"\n  1. Balanced (15-25% filter rate):")
            print(f"     box_conf={best_balanced['box_conf']}, bottle_conf={best_balanced['bottle_conf']}")
            print(f"     Total detections: {best_balanced['total_detections']}")
            print(f"     Filter rate: {best_balanced['avg_filter_rate']:.1f}%")
        
        # 推荐2: 最高过滤率（最保守）
        most_conservative = df.nlargest(1, 'avg_filter_rate').iloc[0]
        print(f"\n  2. Conservative (highest precision):")
        print(f"     box_conf={most_conservative['box_conf']}, bottle_conf={most_conservative['bottle_conf']}")
        print(f"     Total detections: {most_conservative['total_detections']}")
        print(f"     Filter rate: {most_conservative['avg_filter_rate']:.1f}%")
        
        # 推荐3: 最低过滤率（最激进）
        most_aggressive = df.nsmallest(1, 'avg_filter_rate').iloc[0]
        print(f"\n  3. Aggressive (highest recall):")
        print(f"     box_conf={most_aggressive['box_conf']}, bottle_conf={most_aggressive['bottle_conf']}")
        print(f"     Total detections: {most_aggressive['total_detections']}")
        print(f"     Filter rate: {most_aggressive['avg_filter_rate']:.1f}%")
        
        print(f"\n  Results saved to: {output_csv}")
        print()
    
    else:
        print("\n❌ No valid results obtained")

if __name__ == '__main__':
    main()
