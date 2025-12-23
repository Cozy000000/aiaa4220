"""
YOLO优化集成预测脚本 - 基于贝叶斯优化结果
针对bottle和box类别进行特殊处理，使用最佳超参数
"""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import numpy as np
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser(description='Optimized YOLO Ensemble Prediction')
    
    parser.add_argument('--weights', nargs='+', required=True,
                        help='Paths to model weights')
    parser.add_argument('--source', type=str, default='../data/images/test',
                        help='Path to test images directory')
    parser.add_argument('--conf', type=float, default=0.08,
                        help='Base confidence threshold (from Bayesian optimization)')
    parser.add_argument('--iou', type=float, default=0.78,
                        help='NMS IoU threshold (from Bayesian optimization)')
    parser.add_argument('--img', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default='4',
                        help='CUDA device')
    parser.add_argument('--fusion-iou', type=float, default=0.5,
                        help='IoU threshold for box fusion')
    parser.add_argument('--augment', action='store_true', default=True,
                        help='Use Test Time Augmentation (TTA)')
    parser.add_argument('--output', type=str, default='test.bbox.optimized.json',
                        help='Output JSON file')
    
    # 类别特定置信度阈值
    parser.add_argument('--box-conf', type=float, default=0.35,
                        help='Confidence threshold for box class (higher to reduce noise)')
    parser.add_argument('--bottle-conf', type=float, default=0.35,
                        help='Confidence threshold for bottle class (higher to reduce noise)')
    parser.add_argument('--default-conf', type=float, default=0.28,
                        help='Confidence threshold for other classes')
    
    return parser.parse_args()

def compute_iou(box1, box2):
    """计算两个框的IoU (boxes格式: [x1, y1, x2, y2])"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # 交集
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    inter_area = (x2_i - x1_i) * (y2_i - y1_i)
    
    # 并集
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def weighted_boxes_fusion(boxes_list, scores_list, iou_threshold=0.5):
    """
    加权框融合 (Weighted Boxes Fusion)
    boxes_list: 多个模型的框列表，每个元素为 [[x1,y1,x2,y2], ...]
    scores_list: 对应的置信度列表
    """
    if not boxes_list or not any(boxes_list):
        return [], []
    
    # 合并所有框
    all_boxes = []
    all_scores = []
    for boxes, scores in zip(boxes_list, scores_list):
        all_boxes.extend(boxes)
        all_scores.extend(scores)
    
    if not all_boxes:
        return [], []
    
    all_boxes = np.array(all_boxes)
    all_scores = np.array(all_scores)
    
    # 按置信度排序
    indices = np.argsort(all_scores)[::-1]
    all_boxes = all_boxes[indices]
    all_scores = all_scores[indices]
    
    # 融合框
    fused_boxes = []
    fused_scores = []
    used = np.zeros(len(all_boxes), dtype=bool)
    
    for i in range(len(all_boxes)):
        if used[i]:
            continue
        
        current_box = all_boxes[i]
        current_score = all_scores[i]
        
        # 找到所有与当前框重叠的框
        cluster_boxes = [current_box]
        cluster_scores = [current_score]
        used[i] = True
        
        for j in range(i + 1, len(all_boxes)):
            if used[j]:
                continue
            
            iou = compute_iou(current_box, all_boxes[j])
            if iou > iou_threshold:
                cluster_boxes.append(all_boxes[j])
                cluster_scores.append(all_scores[j])
                used[j] = True
        
        # 加权平均框坐标
        cluster_boxes = np.array(cluster_boxes)
        cluster_scores = np.array(cluster_scores)
        
        # 使用置信度加权
        weights = cluster_scores / cluster_scores.sum()
        fused_box = (cluster_boxes.T * weights).T.sum(axis=0)
        fused_score = cluster_scores.mean()  # 平均置信度
        
        fused_boxes.append(fused_box)
        fused_scores.append(fused_score)
    
    return fused_boxes, fused_scores

def apply_class_specific_thresholds(predictions, class_thresholds):
    """
    应用类别特定的置信度阈值过滤
    
    Args:
        predictions: 预测列表，每个元素包含 category_id 和 score
        class_thresholds: 字典 {class_id: threshold}
    
    Returns:
        过滤后的预测列表
    """
    filtered = []
    stats = defaultdict(lambda: {'total': 0, 'kept': 0, 'filtered': 0})
    
    for pred in predictions:
        cls_id = pred['category_id']
        score = pred['score']
        
        threshold = class_thresholds.get(cls_id, class_thresholds.get('default', 0.25))
        stats[cls_id]['total'] += 1
        
        if score >= threshold:
            filtered.append(pred)
            stats[cls_id]['kept'] += 1
        else:
            stats[cls_id]['filtered'] += 1
    
    return filtered, stats

def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("  🔥 YOLO Optimized Ensemble Prediction 🔥")
    print("  Based on Bayesian Hyperparameter Optimization Results")
    print("="*70)
    
    # 类别名称映射
    class_names = [
        'pillow',   # 0
        'box',      # 1
        'book',     # 2
        'bottle',   # 3
        'chair',    # 4
        'mug',      # 5
        'door',     # 6
        'shelf',    # 7
        'plate',    # 8
        'sofa'      # 9
    ]
    
    # 设置类别特定阈值
    class_thresholds = {
        1: args.box_conf,      # box - 提高阈值减少误检
        3: args.bottle_conf,   # bottle - 提高阈值减少误检
        'default': args.default_conf  # 其他类别使用默认阈值
    }
    
    # 检查权重文件
    for weight_path in args.weights:
        if not Path(weight_path).exists():
            print(f"❌ Error: Model weights not found: {weight_path}")
            return
    
    print(f"\n📊 Optimized Configuration:")
    print(f"  Models: {len(args.weights)}")
    for i, w in enumerate(args.weights, 1):
        print(f"    {i}. {Path(w).parent.name}/{Path(w).name}")
    print(f"\n  Hyperparameters (from Bayesian Optimization):")
    print(f"    Base Confidence: {args.conf} (optimized)")
    print(f"    IoU Threshold: {args.iou} (optimized)")
    print(f"    Fusion IoU: {args.fusion_iou}")
    print(f"    TTA Augmentation: {'✅ Enabled' if args.augment else '❌ Disabled'}")
    print(f"\n  Class-Specific Confidence Thresholds:")
    print(f"    📦 box (class 1): {class_thresholds[1]:.3f} ⬆️ (higher to reduce noise)")
    print(f"    🍾 bottle (class 3): {class_thresholds[3]:.3f} ⬆️ (higher to reduce noise)")
    print(f"    🔖 other classes: {class_thresholds['default']:.3f}")
    print(f"\n  Source: {args.source}")
    print(f"  Image size: {args.img}")
    print(f"  Device: {args.device}")
    print(f"  Output: {args.output}")
    
    # 加载所有模型
    print(f"\n📥 Loading {len(args.weights)} models...")
    models = []
    for weight_path in args.weights:
        print(f"  Loading {Path(weight_path).name}...")
        model = YOLO(weight_path)
        models.append(model)
    
    # 获取测试图片列表
    source_path = Path(args.source)
    img_files = sorted(list(source_path.glob('*.jpg')) + list(source_path.glob('*.png')))
    
    print(f"\n🔍 Found {len(img_files)} test images")
    
    # 逐图片进行集成预测
    print("\n🚀 Running optimized ensemble inference...")
    all_predictions = []
    
    for img_path in tqdm(img_files, desc="Optimized Ensemble"):
        # 从文件名提取image_id
        image_id = int(img_path.stem)
        
        # 存储每个类别的检测结果
        class_detections = defaultdict(lambda: {'boxes': [], 'scores': []})
        
        # 每个模型分别预测
        for model_idx, model in enumerate(models):
            results = model(
                str(img_path),
                conf=args.conf,          # 使用优化后的低阈值进行初始预测
                iou=args.iou,             # 使用优化后的高IoU阈值
                imgsz=args.img,
                device=args.device,
                augment=args.augment,     # 启用TTA
                verbose=False
            )[0]
            
            # 提取检测结果
            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
                scores = results.boxes.conf.cpu().numpy()
                classes = results.boxes.cls.cpu().numpy().astype(int)
                
                # 按类别分组
                for box, score, cls in zip(boxes, scores, classes):
                    class_detections[cls]['boxes'].append(box)
                    class_detections[cls]['scores'].append(score)
        
        # 对每个类别分别进行框融合
        for cls_id, detections in class_detections.items():
            boxes_per_model = [detections['boxes']]
            scores_per_model = [detections['scores']]
            
            # 加权框融合
            fused_boxes, fused_scores = weighted_boxes_fusion(
                boxes_per_model, 
                scores_per_model, 
                iou_threshold=args.fusion_iou
            )
            
            # 转换为MM格式并添加到结果
            for box, score in zip(fused_boxes, fused_scores):
                x1, y1, x2, y2 = box
                prediction = {
                    "image_id": image_id,
                    "category_id": int(cls_id),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score)
                }
                all_predictions.append(prediction)
    
    # 应用类别特定的置信度阈值过滤
    print(f"\n🎯 Applying class-specific confidence thresholds...")
    filtered_predictions, filter_stats = apply_class_specific_thresholds(
        all_predictions, 
        class_thresholds
    )
    
    # 保存为JSON
    print(f"\n💾 Saving optimized predictions to {args.output}")
    with open(args.output, 'w') as f:
        json.dump(filtered_predictions, f)
    
    # 统计
    total_images = len(img_files)
    images_with_detections = len(set(p['image_id'] for p in filtered_predictions))
    total_detections = len(filtered_predictions)
    original_detections = len(all_predictions)
    
    print(f"\n📊 Optimization Results:")
    print(f"  Total images: {total_images}")
    print(f"  Images with detections: {images_with_detections}")
    print(f"  Total detections (before filter): {original_detections}")
    print(f"  Total detections (after filter): {total_detections}")
    print(f"  Filtered out: {original_detections - total_detections} ({(original_detections - total_detections)/original_detections*100:.1f}%)")
    print(f"  Average detections per image: {total_detections/total_images:.2f}")
    
    # 类别统计
    class_counts = {i: 0 for i in range(len(class_names))}
    for pred in filtered_predictions:
        class_counts[pred['category_id']] += 1
    
    print(f"\n📈 Detections per class (after filtering):")
    for cls_id, count in class_counts.items():
        if cls_id in filter_stats:
            kept = filter_stats[cls_id]['kept']
            total = filter_stats[cls_id]['total']
            filtered = filter_stats[cls_id]['filtered']
            filter_rate = (filtered / total * 100) if total > 0 else 0
            
            status = ""
            if cls_id in [1, 3]:  # box, bottle
                status = f" 🔍 (filtered {filtered}/{total}, {filter_rate:.1f}%)"
            
            print(f"  {class_names[cls_id]:8s}: {kept:4d}{status}")
    
    print("\n" + "="*70)
    print("  ✅ Optimized Ensemble Prediction Complete!")
    print("="*70)
    print(f"\n📄 Output: {args.output}")
    print(f"\n🎯 Optimization Strategy:")
    print(f"  ✓ Used Bayesian-optimized hyperparameters (conf={args.conf}, iou={args.iou})")
    print(f"  ✓ Applied Test Time Augmentation (TTA)")
    print(f"  ✓ Class-specific thresholds for box and bottle")
    print(f"  ✓ Weighted Box Fusion (WBF) for ensemble")
    print(f"\n💡 Next step:")
    print(f"  cd ../mm/work_dirs/faster-rcnn_r50_fpn_giou_20e/")
    print(f"  python transfer.py --pred {Path(args.output).absolute()} --output submission_optimized.csv")
    print()

if __name__ == '__main__':
    main()
