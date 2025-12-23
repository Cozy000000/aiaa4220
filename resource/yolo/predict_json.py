"""
YOLOv11/v12 预测脚本 - 生成MMDetection格式的JSON
输出格式与MMDetection的test.bbox.json相同，可直接使用transfer.py转换
"""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description='YOLOv11/v12 Prediction - Generate MMDetection format JSON')
    
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to trained model weights (e.g., runs/train/yolov12l_b64_e50_*/weights/best.pt)')
    parser.add_argument('--source', type=str, default='../data/images/test',
                        help='Path to test images directory')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='NMS IoU threshold')
    parser.add_argument('--img', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device (e.g., "0" or "0,1,2,3" for multi-GPU)')
    parser.add_argument('--output', type=str, default='test.bbox.json',
                        help='Output JSON file (default: test.bbox.json)')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("  YOLOv11/v12 → MMDetection JSON Format")
    print("="*70)
    
    # 检查权重文件
    if not Path(args.weights).exists():
        print(f"❌ Error: Model weights not found: {args.weights}")
        return
    
    print(f"\n📊 Configuration:")
    print(f"  Weights: {args.weights}")
    print(f"  Source: {args.source}")
    print(f"  Confidence: {args.conf}")
    print(f"  IoU threshold: {args.iou}")
    print(f"  Image size: {args.img}")
    print(f"  Device: {args.device}")
    print(f"  Output: {args.output}")
    
    # 加载模型
    print(f"\n📥 Loading model...")
    model = YOLO(args.weights)
    
    # 获取测试图片列表
    source_path = Path(args.source)
    img_files = sorted(list(source_path.glob('*.jpg')) + list(source_path.glob('*.png')))
    
    print(f"\n🔍 Found {len(img_files)} test images")
    
    # 预测
    print("\n🚀 Running inference...")
    all_predictions = []
    
    for img_path in tqdm(img_files, desc="Predicting"):
        # 从文件名提取image_id（去掉扩展名）
        image_id = int(img_path.stem)
        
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
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            scores = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)
            
            for box, score, cls in zip(boxes, scores, classes):
                # 转换为MM格式: [x, y, w, h]
                x1, y1, x2, y2 = box
                x = float(x1)
                y = float(y1)
                w = float(x2 - x1)
                h = float(y2 - y1)
                
                prediction = {
                    "image_id": image_id,
                    "category_id": int(cls),
                    "bbox": [x, y, w, h],
                    "score": float(score)
                }
                all_predictions.append(prediction)
    
    # 保存为JSON
    print(f"\n💾 Saving predictions to {args.output}")
    with open(args.output, 'w') as f:
        json.dump(all_predictions, f)
    
    # 统计
    total_images = len(img_files)
    images_with_detections = len(set(p['image_id'] for p in all_predictions))
    total_detections = len(all_predictions)
    
    print(f"\n📊 Prediction Results:")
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
    print("  ✅ Prediction Complete!")
    print("="*70)
    print(f"\n📄 Output: {args.output}")
    print(f"\n💡 Next step:")
    print(f"  Use transfer.py to convert to Kaggle submission format:")
    print(f"  cd ../mm/work_dirs/faster-rcnn_r50_fpn_giou_20e/")
    print(f"  python transfer.py --pred {Path(args.output).absolute()}")
    print()

if __name__ == '__main__':
    main()
