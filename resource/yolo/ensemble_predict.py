"""
YOLO模型集成预测脚本 - 多模型加权框融合(WBF)
使用多个权重文件进行预测，然后对检测框进行融合，生成最终submission.csv
"""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import numpy as np
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser(description='YOLO Ensemble Prediction with Weighted Box Fusion')
    
    parser.add_argument('--weights', nargs='+', required=True,
                        help='Paths to model weights (e.g., best.pt epoch150.pt epoch190.pt)')
    parser.add_argument('--source', type=str, default='../data/images/test',
                        help='Path to test images directory')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.58,
                        help='NMS IoU threshold')
    parser.add_argument('--img', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device')
    parser.add_argument('--fusion-iou', type=float, default=0.5,
                        help='IoU threshold for box fusion')
    parser.add_argument('--weights-method', type=str, default='equal', choices=['equal', 'conf'],
                        help='Weighting method: equal or confidence-based')
    parser.add_argument('--output', type=str, default='test.bbox.ensemble.json',
                        help='Output JSON file')
    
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

def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("  🔥 YOLO Ensemble Prediction - Multi-Model Fusion 🔥")
    print("="*70)
    
    # 检查权重文件
    for weight_path in args.weights:
        if not Path(weight_path).exists():
            print(f"❌ Error: Model weights not found: {weight_path}")
            return
    
    print(f"\n📊 Configuration:")
    print(f"  Models: {len(args.weights)}")
    for i, w in enumerate(args.weights, 1):
        print(f"    {i}. {w}")
    print(f"  Source: {args.source}")
    print(f"  Confidence: {args.conf}")
    print(f"  IoU threshold: {args.iou}")
    print(f"  Fusion IoU: {args.fusion_iou}")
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
    print("\n🚀 Running ensemble inference...")
    all_predictions = []
    
    for img_path in tqdm(img_files, desc="Ensemble Predicting"):
        # 从文件名提取image_id
        image_id = int(img_path.stem)
        
        # 存储每个类别的检测结果
        class_detections = defaultdict(lambda: {'boxes': [], 'scores': []})
        
        # 每个模型分别预测
        for model_idx, model in enumerate(models):
            results = model(
                str(img_path),
                conf=args.conf,
                iou=args.iou,
                imgsz=args.img,
                device=args.device,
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
    
    # 保存为JSON
    print(f"\n💾 Saving ensemble predictions to {args.output}")
    with open(args.output, 'w') as f:
        json.dump(all_predictions, f)
    
    # 统计
    total_images = len(img_files)
    images_with_detections = len(set(p['image_id'] for p in all_predictions))
    total_detections = len(all_predictions)
    
    print(f"\n📊 Ensemble Results:")
    print(f"  Total images: {total_images}")
    print(f"  Images with detections: {images_with_detections}")
    print(f"  Images without detections: {total_images - images_with_detections}")
    print(f"  Total detections: {total_detections}")
    print(f"  Average detections per image: {total_detections/total_images:.2f}")
    
    # 类别统计
    class_names = [
        'pillow', 'box', 'book', 'bottle', 'chair',
        'mug', 'door', 'shelf', 'plate', 'sofa'
    ]
    
    class_counts = {i: 0 for i in range(len(class_names))}
    for pred in all_predictions:
        class_counts[pred['category_id']] += 1
    
    print(f"\n📈 Detections per class:")
    for cls_id, count in class_counts.items():
        if count > 0:
            print(f"  {class_names[cls_id]}: {count}")
    
    print("\n" + "="*70)
    print("  ✅ Ensemble Prediction Complete!")
    print("="*70)
    print(f"\n📄 Output: {args.output}")
    print(f"\n💡 Next step:")
    print(f"  Use transfer.py to convert to Kaggle submission format")
    print()

if __name__ == '__main__':
    main()
