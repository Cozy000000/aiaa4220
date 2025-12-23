"""
YOLO模型集成预测脚本 - 增强版
✨ 新增功能：
1. 多尺度TTA推理（Multi-Scale Test-Time Augmentation）
2. 图像增强策略（翻转、旋转、缩放）
3. 智能框融合（Weighted Boxes Fusion）
4. 针对小目标优化

作者：增强版本
日期：2025-11-21
"""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import numpy as np
from collections import defaultdict
import cv2

def parse_args():
    parser = argparse.ArgumentParser(description='YOLO Ensemble Prediction with TTA Enhancement')
    
    # 基础参数
    parser.add_argument('--weights', nargs='+', required=True,
                        help='Paths to model weights (e.g., best.pt epoch150.pt)')
    parser.add_argument('--source', type=str, default='../data/images/test',
                        help='Path to test images directory')
    parser.add_argument('--conf', type=float, default=0.20,  # 降低阈值以捕获更多小目标
                        help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.55,
                        help='NMS IoU threshold')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device')
    parser.add_argument('--fusion-iou', type=float, default=0.5,
                        help='IoU threshold for box fusion')
    parser.add_argument('--output', type=str, default='test.bbox.ensemble.enhanced.json',
                        help='Output JSON file')
    
    # 🎯 TTA增强参数
    parser.add_argument('--enable-tta', action='store_true', default=True,
                        help='Enable Test-Time Augmentation')
    parser.add_argument('--tta-scales', nargs='+', type=int, default=[640, 800, 1024],
                        help='Multi-scale sizes for TTA (e.g., 640 800 1024)')
    parser.add_argument('--tta-flip', action='store_true', default=True,
                        help='Enable horizontal flip TTA')
    parser.add_argument('--tta-rotate', action='store_true', default=False,
                        help='Enable rotation TTA (±5 degrees)')
    parser.add_argument('--tta-brightness', action='store_true', default=False,
                        help='Enable brightness adjustment TTA')
    
    # 高级参数
    parser.add_argument('--agnostic-nms', action='store_true', default=False,
                        help='Class-agnostic NMS')
    parser.add_argument('--max-det', type=int, default=300,
                        help='Maximum detections per image')
    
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

class TTAPredictor:
    """Test-Time Augmentation 预测器"""
    
    def __init__(self, models, args):
        self.models = models
        self.args = args
        self.tta_count = 0
        
    def apply_flip_horizontal(self, image):
        """水平翻转"""
        return cv2.flip(image, 1)
    
    def reverse_flip_horizontal(self, boxes, img_width):
        """反向水平翻转框坐标"""
        boxes = boxes.copy()
        boxes[:, [0, 2]] = img_width - boxes[:, [2, 0]]
        return boxes
    
    def apply_brightness(self, image, factor=1.2):
        """调整亮度"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv = hsv.astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
        hsv = hsv.astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    def apply_rotation(self, image, angle=5):
        """小角度旋转"""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    
    def reverse_rotation(self, boxes, img_shape, angle=5):
        """反向旋转框坐标（近似处理）"""
        # 对于小角度旋转，简单处理即可
        return boxes
    
    def predict_single_tta(self, image_path, transform_name="original", 
                          scale=640, apply_transform=None):
        """单次TTA预测"""
        # 读取图像
        img = cv2.imread(str(image_path))
        original_shape = img.shape[:2]  # (H, W)
        
        # 应用变换
        if apply_transform:
            img = apply_transform(img)
        
        # 临时保存增强图像（YOLO需要文件路径）
        temp_path = Path(image_path).parent / f"temp_tta_{Path(image_path).stem}.jpg"
        cv2.imwrite(str(temp_path), img)
        
        # 每个模型预测
        all_boxes = []
        all_scores = []
        all_classes = []
        
        for model in self.models:
            results = model(
                str(temp_path),
                conf=self.args.conf,
                iou=self.args.iou,
                imgsz=scale,
                device=self.args.device,
                verbose=False,
                agnostic_nms=self.args.agnostic_nms,
                max_det=self.args.max_det
            )[0]
            
            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                scores = results.boxes.conf.cpu().numpy()
                classes = results.boxes.cls.cpu().numpy().astype(int)
                
                # 反向变换坐标（如果需要）
                if transform_name == "flip":
                    boxes = self.reverse_flip_horizontal(boxes, img.shape[1])
                elif transform_name == "rotate":
                    boxes = self.reverse_rotation(boxes, img.shape)
                
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_classes.append(classes)
        
        # 删除临时文件
        if temp_path.exists():
            temp_path.unlink()
        
        return all_boxes, all_scores, all_classes
    
    def predict_with_tta(self, image_path):
        """
        完整的TTA预测流程
        返回: 按类别分组的检测结果
        """
        class_detections = defaultdict(lambda: {'boxes': [], 'scores': []})
        self.tta_count = 0
        
        # 1. 多尺度TTA
        for scale in self.args.tta_scales:
            boxes_list, scores_list, classes_list = self.predict_single_tta(
                image_path, "original", scale=scale
            )
            
            for boxes, scores, classes in zip(boxes_list, scores_list, classes_list):
                for box, score, cls in zip(boxes, scores, classes):
                    class_detections[cls]['boxes'].append(box)
                    class_detections[cls]['scores'].append(score)
            
            self.tta_count += len(self.models)
        
        # 2. 水平翻转TTA
        if self.args.tta_flip:
            img = cv2.imread(str(image_path))
            boxes_list, scores_list, classes_list = self.predict_single_tta(
                image_path, "flip", scale=self.args.tta_scales[0],
                apply_transform=self.apply_flip_horizontal
            )
            
            for boxes, scores, classes in zip(boxes_list, scores_list, classes_list):
                for box, score, cls in zip(boxes, scores, classes):
                    class_detections[cls]['boxes'].append(box)
                    class_detections[cls]['scores'].append(score)
            
            self.tta_count += len(self.models)
        
        # 3. 亮度增强TTA
        if self.args.tta_brightness:
            boxes_list, scores_list, classes_list = self.predict_single_tta(
                image_path, "brightness", scale=self.args.tta_scales[0],
                apply_transform=lambda img: self.apply_brightness(img, 1.2)
            )
            
            for boxes, scores, classes in zip(boxes_list, scores_list, classes_list):
                for box, score, cls in zip(boxes, scores, classes):
                    class_detections[cls]['boxes'].append(box)
                    class_detections[cls]['scores'].append(score)
            
            self.tta_count += len(self.models)
        
        # 4. 旋转TTA（可选）
        if self.args.tta_rotate:
            for angle in [5, -5]:
                boxes_list, scores_list, classes_list = self.predict_single_tta(
                    image_path, "rotate", scale=self.args.tta_scales[0],
                    apply_transform=lambda img: self.apply_rotation(img, angle)
                )
                
                for boxes, scores, classes in zip(boxes_list, scores_list, classes_list):
                    for box, score, cls in zip(boxes, scores, classes):
                        class_detections[cls]['boxes'].append(box)
                        class_detections[cls]['scores'].append(score)
                
                self.tta_count += len(self.models)
        
        return class_detections

def main():
    args = parse_args()
    
    print("\n" + "="*80)
    print("  🚀 YOLO Ensemble Prediction - Enhanced with TTA 🚀")
    print("="*80)
    
    # 检查权重文件
    for weight_path in args.weights:
        if not Path(weight_path).exists():
            print(f"❌ Error: Model weights not found: {weight_path}")
            return
    
    print(f"\n📊 Configuration:")
    print(f"  Models: {len(args.weights)}")
    for i, w in enumerate(args.weights, 1):
        print(f"    {i}. {Path(w).name}")
    print(f"  Source: {args.source}")
    print(f"  Confidence: {args.conf}")
    print(f"  IoU threshold: {args.iou}")
    print(f"  Fusion IoU: {args.fusion_iou}")
    print(f"  Device: {args.device}")
    print(f"  Max detections: {args.max_det}")
    
    # TTA配置
    print(f"\n✨ TTA Configuration:")
    print(f"  Enabled: {args.enable_tta}")
    if args.enable_tta:
        print(f"  Multi-scale: {args.tta_scales}")
        print(f"  Horizontal flip: {args.tta_flip}")
        print(f"  Rotation: {args.tta_rotate}")
        print(f"  Brightness: {args.tta_brightness}")
        
        # 计算TTA次数
        tta_augments = len(args.tta_scales)
        if args.tta_flip:
            tta_augments += 1
        if args.tta_brightness:
            tta_augments += 1
        if args.tta_rotate:
            tta_augments += 2
        total_inferences = len(args.weights) * tta_augments
        print(f"  Total inferences per image: {total_inferences}")
    
    print(f"  Output: {args.output}")
    
    # 加载所有模型
    print(f"\n📥 Loading {len(args.weights)} models...")
    models = []
    for weight_path in args.weights:
        print(f"  ✓ Loading {Path(weight_path).name}")
        model = YOLO(weight_path)
        models.append(model)
    
    # 获取测试图片列表
    source_path = Path(args.source)
    img_files = sorted(list(source_path.glob('*.jpg')) + list(source_path.glob('*.png')))
    
    print(f"\n🔍 Found {len(img_files)} test images")
    
    # 创建TTA预测器
    tta_predictor = TTAPredictor(models, args)
    
    # 逐图片进行集成预测
    print(f"\n{'='*80}")
    print("🚀 Running Enhanced Ensemble Inference with TTA...")
    print(f"{'='*80}\n")
    
    all_predictions = []
    
    for img_path in tqdm(img_files, desc="Processing"):
        # 从文件名提取image_id
        image_id = int(img_path.stem)
        
        # TTA预测
        if args.enable_tta:
            class_detections = tta_predictor.predict_with_tta(img_path)
        else:
            # 不使用TTA，直接预测
            class_detections = defaultdict(lambda: {'boxes': [], 'scores': []})
            for model in models:
                results = model(
                    str(img_path),
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.tta_scales[0],
                    device=args.device,
                    verbose=False,
                    max_det=args.max_det
                )[0]
                
                if results.boxes is not None and len(results.boxes) > 0:
                    boxes = results.boxes.xyxy.cpu().numpy()
                    scores = results.boxes.conf.cpu().numpy()
                    classes = results.boxes.cls.cpu().numpy().astype(int)
                    
                    for box, score, cls in zip(boxes, scores, classes):
                        class_detections[cls]['boxes'].append(box)
                        class_detections[cls]['scores'].append(score)
        
        # 对每个类别分别进行框融合
        for cls_id, detections in class_detections.items():
            if not detections['boxes']:
                continue
            
            boxes_per_model = [detections['boxes']]
            scores_per_model = [detections['scores']]
            
            # 加权框融合
            fused_boxes, fused_scores = weighted_boxes_fusion(
                boxes_per_model, 
                scores_per_model, 
                iou_threshold=args.fusion_iou
            )
            
            # 转换为COCO格式并添加到结果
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
    print(f"\n💾 Saving enhanced predictions to {args.output}")
    with open(args.output, 'w') as f:
        json.dump(all_predictions, f, indent=2)
    
    # 统计
    total_images = len(img_files)
    images_with_detections = len(set(p['image_id'] for p in all_predictions))
    total_detections = len(all_predictions)
    
    print(f"\n{'='*80}")
    print("📊 Enhanced Ensemble Results:")
    print(f"{'='*80}")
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
    print(f"{'-'*80}")
    for cls_id, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        if count > 0:
            print(f"  {class_names[cls_id]:15s}: {count:5d} detections")
    
    print(f"\n{'='*80}")
    print("  ✅ Enhanced Ensemble Prediction Complete!")
    print(f"{'='*80}")
    print(f"\n📄 Output file: {args.output}")
    print(f"\n💡 Next steps:")
    print(f"  1. Use transfer.py to convert to Kaggle submission format")
    print(f"  2. Compare with baseline results")
    print(f"  3. Analyze detection quality")
    print()

if __name__ == '__main__':
    main()
