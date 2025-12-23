#!/usr/bin/env python3
"""
查看超参数优化结果
支持查询SQLite数据库中的优化记录
"""
import argparse
import sqlite3
from pathlib import Path
import pandas as pd

def view_results(db_file, top_n=10, sort_by='mAP50'):
    """查看优化结果"""
    
    if not Path(db_file).exists():
        print(f"❌ 数据库文件不存在: {db_file}")
        return
    
    conn = sqlite3.connect(db_file)
    
    # 读取所有试验
    df = pd.read_sql_query("SELECT * FROM trials ORDER BY mAP50 DESC", conn)
    
    print("\n" + "="*100)
    print("  超参数优化结果")
    print("="*100)
    
    # 总体统计
    total = len(df)
    success = len(df[df['status'] == 'success'])
    failed = total - success
    
    print(f"\n📊 总体统计:")
    print(f"  总试验数: {total}")
    print(f"  成功: {success}")
    print(f"  失败: {failed}")
    
    if success > 0:
        print(f"  最佳 mAP@0.5: {df['mAP50'].max():.4f}")
        print(f"  平均 mAP@0.5: {df[df['status']=='success']['mAP50'].mean():.4f}")
        print(f"  最差 mAP@0.5: {df[df['status']=='success']['mAP50'].min():.4f}")
    
    # 显示Top N结果
    print(f"\n🏆 Top {top_n} 试验结果:")
    print("-"*100)
    
    top_df = df[df['status'] == 'success'].head(top_n)
    
    for idx, row in top_df.iterrows():
        print(f"\nTrial {row['trial_id']} - mAP@0.5: {row['mAP50']:.4f} | mAP@0.5:0.95: {row['mAP50_95']:.4f}")
        print(f"  时间: {row['timestamp']}")
        print(f"  参数: img={row['img']}, hsv_h={row['hsv_h']:.3f}, hsv_s={row['hsv_s']:.3f}, "
              f"hsv_v={row['hsv_v']:.3f}")
        print(f"        degrees={row['degrees']:.2f}, translate={row['translate']:.3f}, "
              f"scale={row['scale']:.3f}")
        print(f"        mosaic={row['mosaic']:.3f}, mixup={row['mixup']:.3f}")
    
    # 失败的试验
    if failed > 0:
        print(f"\n❌ 失败的试验:")
        print("-"*100)
        failed_df = df[df['status'] != 'success']
        for idx, row in failed_df.iterrows():
            print(f"  Trial {row['trial_id']}: {row['status']}")
    
    # 参数分析
    if success > 5:
        print(f"\n📈 参数统计 (成功的试验):")
        print("-"*100)
        success_df = df[df['status'] == 'success']
        
        params = ['img', 'hsv_h', 'hsv_s', 'hsv_v', 'degrees', 'translate', 'scale', 'mosaic', 'mixup']
        for param in params:
            print(f"  {param:12s}: 均值={success_df[param].mean():.3f}, "
                  f"最小={success_df[param].min():.3f}, "
                  f"最大={success_df[param].max():.3f}")
    
    conn.close()
    
    print("\n" + "="*100 + "\n")


def export_csv(db_file, output_file):
    """导出为CSV"""
    if not Path(db_file).exists():
        print(f"❌ 数据库文件不存在: {db_file}")
        return
    
    conn = sqlite3.connect(db_file)
    df = pd.read_sql_query("SELECT * FROM trials ORDER BY mAP50 DESC", conn)
    conn.close()
    
    df.to_csv(output_file, index=False)
    print(f"✅ 结果已导出到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='查看超参数优化结果')
    parser.add_argument('--db', type=str, required=True,
                        help='SQLite数据库文件路径')
    parser.add_argument('--top', type=int, default=10,
                        help='显示Top N结果')
    parser.add_argument('--export', type=str, default=None,
                        help='导出为CSV文件')
    
    args = parser.parse_args()
    
    # 查看结果
    view_results(args.db, top_n=args.top)
    
    # 导出CSV
    if args.export:
        export_csv(args.db, args.export)


if __name__ == '__main__':
    main()
