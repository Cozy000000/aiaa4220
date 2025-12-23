"""
YOLOv11/v12 预测脚本
用于生成Kaggle提交文件和可视化结果
支持YOLOv11和YOLOv12所有模型
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description='YOLOv11/v12 Prediction for EgoObjects Dataset')
    
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to trained model weights')
    parser.add_argument('--source', type=str, default='../data/images/test',
                        help='Path to test images or single image')
    parser.add_argument('--data', type=str, default='../data/dataset.yaml',
                        help='Path to dataset.yaml')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='NMS IoU threshold')
    parser.add_argument('--img', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device')
    parser.add_argument('--save-txt', action='store_true',
                        help='Save results to txt files')
    parser.add_argument('--save-conf', action='store_true',
                        help='Save confidences in txt files')
    parser.add_argument('--save-img', action='store_true',
                        help='Save visualized images')
    parser.add_argument('--project', type=str, default='runs/predict',
                        help='Save results to project/name')
    parser.add_argument('--name', type=str, default='exp',
                        help='Save results to project/name')
    parser.add_argument('--output', type=str, default='submission.csv',
                        help='Output CSV file for Kaggle submission')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize predictions')
    
    return parser.parse_args()

def create_submission_csv(predictions, output_file, class_names):
    """
    创建Kaggle提交CSV文件
    格式: image_id, PredictionString
    PredictionString: class_id confidence x_min y_min x_max y_max ...
    """
    print(f"\n📝 Creating submission file: {output_file}")
    
    lines = ['image_id,PredictionString\n']
    
    for img_id, detections in tqdm(predictions.items(), desc="Creating submission"):
        pred_str = ""
        
        for det in detections:
            class_id = det['class_id']
            conf = det['confidence']
            bbox = det['bbox']  # [x_min, y_min, x_max, y_max]
            
            # 格式: class_id confidence x_min y_min x_max y_max
            pred_str += f"{class_id} {conf:.6f} {bbox[0]:.2f} {bbox[1]:.2f} {bbox[2]:.2f} {bbox[3]:.2f} "
        
        # 去掉末尾空格
        pred_str = pred_str.strip()
        
        # 如果没有检测到任何对象，PredictionString为空
        lines.append(f"{img_id},{pred_str}\n")
    
    # 写入文件
    with open(output_file, 'w') as f:
        f.writelines(lines)
    
    print(f"✅ Submission file created: {output_file}")
    print(f"   Total images: {len(predictions)}")
    print(f"   Total detections: {sum(len(dets) for dets in predictions.values())}")

def visualize_prediction(img_path, detections, class_names, save_path):
    """
    可视化预测结果
    """
    # 读取图片
    img = cv2.imread(str(img_path))
    if img is None:
        return
    
    # 颜色映射 (BGR格式)
    colors = [
        (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
        (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70),
        (0, 0, 192), (250, 170, 30)
    ]
    
    # 绘制检测框
    for det in detections:
        class_id = det['class_id']
        conf = det['confidence']
        bbox = det['bbox']  # [x_min, y_min, x_max, y_max]
        
        x1, y1, x2, y2 = map(int, bbox)
        color = colors[class_id % len(colors)]
        
        # 绘制边界框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签
        label = f"{class_names[class_id]}: {conf:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y1_label = max(y1, label_size[1] + 10)
        
        cv2.rectangle(img, (x1, y1_label - label_size[1] - 10), 
                     (x1 + label_size[0], y1_label), color, -1)
        cv2.putText(img, label, (x1, y1_label - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # 保存图片
    cv2.imwrite(str(save_path), img)

def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("  YOLOv11/v12 Prediction on EgoObjects Dataset")
    print("="*70)
    
    # 检查权重文件
    if not Path(args.weights).exists():
        print(f"❌ Error: Model weights not found: {args.weights}")
        return
    
    print(f"\n📊 Prediction Configuration:")
    print(f"  Weights: {args.weights}")
    print(f"  Source: {args.source}")
    print(f"  Confidence: {args.conf}")
    print(f"  IoU threshold: {args.iou}")
    print(f"  Image size: {args.img}")
    print(f"  Device: {args.device}")
    print(f"  Output CSV: {args.output}")
    
    # 加载模型
    print(f"\n📥 Loading model...")
    model = YOLO(args.weights)
    
    # 类别名称
    class_names = [
        'pillow', 'box', 'book', 'bottle', 'chair',
        'mug', 'door', 'shelf', 'plate', 'sofa'
    ]
    
    # 获取测试图片列表
    source_path = Path(args.source)
    if source_path.is_file():
        # 单张图片
        img_files = [source_path]
    else:
        # 目录
        img_files = list(source_path.glob('*.jpg')) + list(source_path.glob('*.png'))
    
    print(f"\n🔍 Found {len(img_files)} images")
    
    # 创建输出目录
    if args.visualize or args.save_img:
        vis_dir = Path(args.project) / args.name
        vis_dir.mkdir(parents=True, exist_ok=True)
        print(f"📁 Visualization output: {vis_dir}")
    
    # 预测
    print("\n🚀 Running inference...")
    predictions = {}
    
    for img_path in tqdm(img_files, desc="Predicting"):
        # 运行推理
        results = model(
            str(img_path),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.img,
            device=args.device,
            verbose=False
        )[0]
        
        # 提取检测结果
        detections = []
        
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            scores = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)
            
            for box, score, cls in zip(boxes, scores, classes):
                detections.append({
                    'class_id': int(cls),
                    'confidence': float(score),
                    'bbox': box.tolist()  # [x1, y1, x2, y2]
                })
        
        # 使用文件名（不含扩展名）作为image_id
        img_id = img_path.stem
        predictions[img_id] = detections
        
        # 可视化
        if args.visualize and detections:
            save_path = vis_dir / img_path.name
            visualize_prediction(img_path, detections, class_names, save_path)
    
    # 统计结果
    total_detections = sum(len(dets) for dets in predictions.values())
    images_with_detections = sum(1 for dets in predictions.values() if len(dets) > 0)
    
    print(f"\n📊 Prediction Results:")
    print(f"  Total images: {len(predictions)}")
    print(f"  Images with detections: {images_with_detections}")
    print(f"  Total detections: {total_detections}")
    print(f"  Average detections per image: {total_detections/len(predictions):.2f}")
    
    # 类别统计
    class_counts = {i: 0 for i in range(len(class_names))}
    for dets in predictions.values():
        for det in dets:
            class_counts[det['class_id']] += 1
    
    print(f"\n📈 Detections per class:")
    for cls_id, count in class_counts.items():
        if count > 0:
            print(f"  {class_names[cls_id]}: {count}")
    
    # 创建提交文件
    create_submission_csv(predictions, args.output, class_names)
    
    print("\n" + "="*70)
    print("  ✅ Prediction Complete!")
    print("="*70)
    print(f"\n📄 Submission file: {args.output}")
    
    if args.visualize:
        print(f"🖼️  Visualizations: {vis_dir}")
    
    print("\n💡 Next steps:")
    print(f"  1. Submit {args.output} to Kaggle")
    print(f"  2. Check visualization in {vis_dir if args.visualize else 'N/A'}")
    print("\n")

if __name__ == '__main__':
    main()
