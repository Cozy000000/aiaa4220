"""
超参数搜索脚本 - 优化YOLO预测的conf和iou阈值
通过验证集找到最佳的置信度阈值和NMS IoU阈值
"""
import argparse
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import itertools
from datetime import datetime

def parse_args():
    parser = argparse.ArgumentParser(description='YOLO Hyperparameter Search for conf and iou')
    
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to trained model weights')
    parser.add_argument('--data', type=str, default='../data/dataset.yaml',
                        help='Path to dataset.yaml')
    parser.add_argument('--img', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device')
    
    # 搜索范围
    parser.add_argument('--conf-min', type=float, default=0.001,
                        help='Minimum confidence threshold')
    parser.add_argument('--conf-max', type=float, default=0.5,
                        help='Maximum confidence threshold')
    parser.add_argument('--conf-step', type=float, default=0.05,
                        help='Confidence step size')
    
    parser.add_argument('--iou-min', type=float, default=0.3,
                        help='Minimum NMS IoU threshold')
    parser.add_argument('--iou-max', type=float, default=0.7,
                        help='Maximum NMS IoU threshold')
    parser.add_argument('--iou-step', type=float, default=0.05,
                        help='IoU step size')
    
    parser.add_argument('--output', type=str, default='hyperparameter_search_results.json',
                        help='Output JSON file with results')
    
    return parser.parse_args()


def calculate_iou(box1, box2):
    """计算两个框的IoU"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # 交集
    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)
    
    inter_w = max(0, inter_xmax - inter_xmin)
    inter_h = max(0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h
    
    # 并集
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def evaluate_predictions(predictions, ground_truths, iou_threshold=0.5):
    """
    计算mAP
    predictions: list of {image_id, category_id, bbox, score}
    ground_truths: list of {image_id, category_id, bbox}
    """
    # 按类别组织
    pred_by_class = {}
    gt_by_class = {}
    
    for pred in predictions:
        cls = pred['category_id']
        if cls not in pred_by_class:
            pred_by_class[cls] = []
        pred_by_class[cls].append(pred)
    
    for gt in ground_truths:
        cls = gt['category_id']
        if cls not in gt_by_class:
            gt_by_class[cls] = {}
        img_id = gt['image_id']
        if img_id not in gt_by_class[cls]:
            gt_by_class[cls][img_id] = []
        gt_by_class[cls][img_id].append(gt)
    
    # 计算每个类别的AP
    aps = []
    class_results = {}
    
    all_classes = set(list(pred_by_class.keys()) + list(gt_by_class.keys()))
    
    for cls in all_classes:
        class_preds = pred_by_class.get(cls, [])
        class_gts = gt_by_class.get(cls, {})
        
        # 按score排序
        class_preds = sorted(class_preds, key=lambda x: x['score'], reverse=True)
        
        # 计算TP和FP
        tp = np.zeros(len(class_preds))
        fp = np.zeros(len(class_preds))
        
        # 记录已匹配的GT
        matched_gts = {img_id: [False] * len(gts) for img_id, gts in class_gts.items()}
        
        total_gts = sum(len(gts) for gts in class_gts.values())
        
        for pred_idx, pred in enumerate(class_preds):
            img_id = pred['image_id']
            pred_bbox = pred['bbox']  # [x, y, w, h]
            pred_box = [pred_bbox[0], pred_bbox[1], 
                       pred_bbox[0] + pred_bbox[2], pred_bbox[1] + pred_bbox[3]]
            
            if img_id not in class_gts:
                fp[pred_idx] = 1
                continue
            
            # 找最佳匹配的GT
            max_iou = 0
            max_gt_idx = -1
            
            for gt_idx, gt in enumerate(class_gts[img_id]):
                if matched_gts[img_id][gt_idx]:
                    continue
                    
                gt_bbox = gt['bbox']
                gt_box = [gt_bbox[0], gt_bbox[1],
                         gt_bbox[0] + gt_bbox[2], gt_bbox[1] + gt_bbox[3]]
                
                iou = calculate_iou(pred_box, gt_box)
                if iou > max_iou:
                    max_iou = iou
                    max_gt_idx = gt_idx
            
            # 判断TP或FP
            if max_iou >= iou_threshold and max_gt_idx >= 0:
                tp[pred_idx] = 1
                matched_gts[img_id][max_gt_idx] = True
            else:
                fp[pred_idx] = 1
        
        # 计算precision和recall
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / (total_gts + 1e-6)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
        
        # 计算AP (11-point interpolation)
        ap = 0
        for t in np.linspace(0, 1, 11):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11
        
        aps.append(ap)
        class_results[cls] = {
            'ap': float(ap),
            'total_predictions': len(class_preds),
            'total_ground_truths': total_gts,
            'true_positives': int(np.sum(tp)),
            'false_positives': int(np.sum(fp))
        }
    
    mAP = np.mean(aps) if aps else 0
    
    return mAP, class_results


def load_ground_truths(data_yaml_path):
    """从YOLO格式标注加载ground truth"""
    import yaml
    
    with open(data_yaml_path, 'r') as f:
        data_cfg = yaml.safe_load(f)
    
    dataset_root = Path(data_cfg['path'])
    val_img_dir = dataset_root / data_cfg['val']
    val_label_dir = val_img_dir.parent.parent / 'labels' / 'val'
    
    ground_truths = []
    
    # 获取所有验证图片
    img_files = sorted(list(val_img_dir.glob('*.jpg')) + list(val_img_dir.glob('*.png')))
    
    for img_path in img_files:
        image_id = int(img_path.stem)
        label_path = val_label_dir / f"{img_path.stem}.txt"
        
        if not label_path.exists():
            continue
        
        # 读取图片尺寸
        from PIL import Image
        img = Image.open(img_path)
        img_w, img_h = img.size
        
        # 读取标注
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                cls = int(parts[0])
                x_center = float(parts[1]) * img_w
                y_center = float(parts[2]) * img_h
                width = float(parts[3]) * img_w
                height = float(parts[4]) * img_h
                
                # 转换为 [x, y, w, h]
                x = x_center - width / 2
                y = y_center - height / 2
                
                ground_truths.append({
                    'image_id': image_id,
                    'category_id': cls,
                    'bbox': [x, y, width, height]
                })
    
    return ground_truths, img_files


def run_inference(model, img_files, conf, iou, img_size, device):
    """运行推理并返回预测结果"""
    predictions = []
    
    for img_path in img_files:
        image_id = int(img_path.stem)
        
        results = model(
            str(img_path),
            conf=conf,
            iou=iou,
            imgsz=img_size,
            device=device,
            verbose=False
        )[0]
        
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            scores = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)
            
            for box, score, cls in zip(boxes, scores, classes):
                x1, y1, x2, y2 = box
                x = float(x1)
                y = float(y1)
                w = float(x2 - x1)
                h = float(y2 - y1)
                
                predictions.append({
                    'image_id': image_id,
                    'category_id': int(cls),
                    'bbox': [x, y, w, h],
                    'score': float(score)
                })
    
    return predictions


def main():
    args = parse_args()
    
    print("\n" + "="*80)
    print("  🔍 YOLO Hyperparameter Search - conf & iou Optimization")
    print("="*80)
    print(f"\n📊 Configuration:")
    print(f"  Weights: {args.weights}")
    print(f"  Dataset: {args.data}")
    print(f"  Image size: {args.img}")
    print(f"  Device: {args.device}")
    print(f"\n🎯 Search Space:")
    print(f"  Confidence: [{args.conf_min}, {args.conf_max}] step {args.conf_step}")
    print(f"  IoU: [{args.iou_min}, {args.iou_max}] step {args.iou_step}")
    
    # 生成搜索空间
    conf_values = np.arange(args.conf_min, args.conf_max + args.conf_step, args.conf_step)
    iou_values = np.arange(args.iou_min, args.iou_max + args.iou_step, args.iou_step)
    
    total_combinations = len(conf_values) * len(iou_values)
    print(f"\n📈 Total combinations to test: {total_combinations}")
    
    # 加载模型
    print(f"\n📥 Loading model...")
    model = YOLO(args.weights)
    
    # 加载ground truth
    print(f"📥 Loading ground truths from validation set...")
    ground_truths, img_files = load_ground_truths(args.data)
    print(f"  Found {len(img_files)} validation images")
    print(f"  Found {len(ground_truths)} ground truth annotations")
    
    # 搜索
    print(f"\n🚀 Starting hyperparameter search...")
    print()
    
    results = []
    best_map = 0
    best_params = None
    
    for conf, iou in tqdm(list(itertools.product(conf_values, iou_values)), 
                          desc="Searching"):
        # 运行推理
        predictions = run_inference(model, img_files, conf, iou, args.img, args.device)
        
        # 评估
        mAP, class_results = evaluate_predictions(predictions, ground_truths, iou_threshold=0.5)
        
        result = {
            'conf': float(conf),
            'iou': float(iou),
            'mAP': float(mAP),
            'total_predictions': len(predictions),
            'class_results': class_results
        }
        results.append(result)
        
        # 更新最佳结果
        if mAP > best_map:
            best_map = mAP
            best_params = (conf, iou)
            print(f"\n✨ New best: conf={conf:.3f}, iou={iou:.3f}, mAP={mAP:.4f}")
    
    # 排序结果
    results = sorted(results, key=lambda x: x['mAP'], reverse=True)
    
    # 保存结果
    output_data = {
        'search_config': {
            'weights': args.weights,
            'data': args.data,
            'conf_range': [float(args.conf_min), float(args.conf_max), float(args.conf_step)],
            'iou_range': [float(args.iou_min), float(args.iou_max), float(args.iou_step)],
            'total_combinations': total_combinations,
            'timestamp': datetime.now().isoformat()
        },
        'best_result': {
            'conf': float(best_params[0]),
            'iou': float(best_params[1]),
            'mAP': float(best_map)
        },
        'top_10_results': results[:10],
        'all_results': results
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # 打印结果
    print("\n" + "="*80)
    print("  🎯 Hyperparameter Search Complete!")
    print("="*80)
    print(f"\n🏆 Best Parameters:")
    print(f"  Confidence: {best_params[0]:.3f}")
    print(f"  IoU: {best_params[1]:.3f}")
    print(f"  mAP@0.5: {best_map:.4f}")
    
    print(f"\n📊 Top 10 Results:")
    print(f"{'Rank':<6} {'Conf':<8} {'IoU':<8} {'mAP':<10} {'Predictions':<12}")
    print("-" * 50)
    for i, result in enumerate(results[:10], 1):
        print(f"{i:<6} {result['conf']:<8.3f} {result['iou']:<8.3f} "
              f"{result['mAP']:<10.4f} {result['total_predictions']:<12}")
    
    print(f"\n💾 Full results saved to: {args.output}")
    
    # 生成可视化脚本建议
    print(f"\n💡 Visualize results:")
    print(f"  python plot_hyperparameter_search.py --input {args.output}")
    
    print()

if __name__ == '__main__':
    main()
