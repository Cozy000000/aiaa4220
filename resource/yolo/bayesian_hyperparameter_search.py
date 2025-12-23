"""
贝叶斯优化超参数搜索 - 优化YOLO预测的conf和iou阈值
使用Optuna进行高效的超参数搜索
"""
import argparse
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
from datetime import datetime
import optuna
from optuna.samplers import TPESampler
import yaml
from PIL import Image

def parse_args():
    parser = argparse.ArgumentParser(description='Bayesian Hyperparameter Search for YOLO conf and iou')
    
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
    parser.add_argument('--conf-max', type=float, default=0.4,
                        help='Maximum confidence threshold')
    
    parser.add_argument('--iou-min', type=float, default=0.55,
                        help='Minimum NMS IoU threshold')
    parser.add_argument('--iou-max', type=float, default=0.95,
                        help='Maximum NMS IoU threshold')
    
    # 贝叶斯优化参数
    parser.add_argument('--n-trials', type=int, default=50,
                        help='Number of trials for Bayesian optimization')
    parser.add_argument('--n-jobs', type=int, default=1,
                        help='Number of parallel jobs (use 1 for GPU)')
    
    parser.add_argument('--output', type=str, default='bayesian_search_results.json',
                        help='Output JSON file with results')
    parser.add_argument('--study-name', type=str, default=None,
                        help='Optuna study name (for resuming)')
    
    return parser.parse_args()


def calculate_iou(box1, box2):
    """计算两个框的IoU"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)
    
    inter_w = max(0, inter_xmax - inter_xmin)
    inter_h = max(0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h
    
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def evaluate_predictions(predictions, ground_truths, iou_threshold=0.5):
    """计算mAP@0.5"""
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
    
    aps = []
    all_classes = set(list(pred_by_class.keys()) + list(gt_by_class.keys()))
    
    for cls in all_classes:
        class_preds = pred_by_class.get(cls, [])
        class_gts = gt_by_class.get(cls, {})
        
        class_preds = sorted(class_preds, key=lambda x: x['score'], reverse=True)
        
        tp = np.zeros(len(class_preds))
        fp = np.zeros(len(class_preds))
        
        matched_gts = {img_id: [False] * len(gts) for img_id, gts in class_gts.items()}
        total_gts = sum(len(gts) for gts in class_gts.values())
        
        for pred_idx, pred in enumerate(class_preds):
            img_id = pred['image_id']
            pred_bbox = pred['bbox']
            pred_box = [pred_bbox[0], pred_bbox[1], 
                       pred_bbox[0] + pred_bbox[2], pred_bbox[1] + pred_bbox[3]]
            
            if img_id not in class_gts:
                fp[pred_idx] = 1
                continue
            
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
            
            if max_iou >= iou_threshold and max_gt_idx >= 0:
                tp[pred_idx] = 1
                matched_gts[img_id][max_gt_idx] = True
            else:
                fp[pred_idx] = 1
        
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / (total_gts + 1e-6)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
        
        # 11-point interpolation
        ap = 0
        for t in np.linspace(0, 1, 11):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11
        
        aps.append(ap)
    
    mAP = np.mean(aps) if aps else 0
    return mAP


def load_ground_truths(data_yaml_path):
    """从YOLO格式标注加载ground truth"""
    with open(data_yaml_path, 'r') as f:
        data_cfg = yaml.safe_load(f)
    
    dataset_root = Path(data_cfg['path'])
    val_img_dir = dataset_root / data_cfg['val']
    val_label_dir = val_img_dir.parent.parent / 'labels' / 'val'
    
    ground_truths = []
    img_files = sorted(list(val_img_dir.glob('*.jpg')) + list(val_img_dir.glob('*.png')))
    
    for img_path in img_files:
        image_id = int(img_path.stem)
        label_path = val_label_dir / f"{img_path.stem}.txt"
        
        if not label_path.exists():
            continue
        
        img = Image.open(img_path)
        img_w, img_h = img.size
        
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


class OptunaObjective:
    """Optuna目标函数"""
    def __init__(self, model, img_files, ground_truths, img_size, device, 
                 conf_min, conf_max, iou_min, iou_max):
        self.model = model
        self.img_files = img_files
        self.ground_truths = ground_truths
        self.img_size = img_size
        self.device = device
        self.conf_min = conf_min
        self.conf_max = conf_max
        self.iou_min = iou_min
        self.iou_max = iou_max
        self.trial_results = []
    
    def __call__(self, trial):
        # 采样超参数
        conf = trial.suggest_float('conf', self.conf_min, self.conf_max, log=True)
        iou = trial.suggest_float('iou', self.iou_min, self.iou_max)
        
        # 运行推理
        predictions = run_inference(self.model, self.img_files, conf, iou, 
                                   self.img_size, self.device)
        
        # 评估
        mAP = evaluate_predictions(predictions, self.ground_truths, iou_threshold=0.5)
        
        # 记录结果
        self.trial_results.append({
            'trial': trial.number,
            'conf': conf,
            'iou': iou,
            'mAP': mAP,
            'total_predictions': len(predictions)
        })
        
        return mAP


def main():
    args = parse_args()
    
    print("\n" + "="*80)
    print("  🎯 Bayesian Hyperparameter Optimization (Optuna)")
    print("="*80)
    print(f"\n📊 Configuration:")
    print(f"  Weights: {args.weights}")
    print(f"  Dataset: {args.data}")
    print(f"  Image size: {args.img}")
    print(f"  Device: {args.device}")
    print(f"\n🎯 Search Space:")
    print(f"  Confidence: [{args.conf_min}, {args.conf_max}]")
    print(f"  IoU: [{args.iou_min}, {args.iou_max}]")
    print(f"\n🔬 Optimization:")
    print(f"  Algorithm: Tree-structured Parzen Estimator (TPE)")
    print(f"  Number of trials: {args.n_trials}")
    print(f"  Parallel jobs: {args.n_jobs}")
    
    # 加载模型
    print(f"\n📥 Loading model...")
    model = YOLO(args.weights)
    
    # 加载ground truth
    print(f"📥 Loading ground truths from validation set...")
    ground_truths, img_files = load_ground_truths(args.data)
    print(f"  Found {len(img_files)} validation images")
    print(f"  Found {len(ground_truths)} ground truth annotations")
    
    # 创建Optuna study
    study_name = args.study_name or f"yolo_hyperparam_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    print(f"\n🚀 Starting Bayesian optimization...")
    print(f"  Study name: {study_name}")
    print()
    
    sampler = TPESampler(seed=42, n_startup_trials=10)
    study = optuna.create_study(
        study_name=study_name,
        direction='maximize',
        sampler=sampler
    )
    
    # 创建目标函数
    objective = OptunaObjective(
        model, img_files, ground_truths, args.img, args.device,
        args.conf_min, args.conf_max, args.iou_min, args.iou_max
    )
    
    # 运行优化
    study.optimize(objective, n_trials=args.n_trials, n_jobs=args.n_jobs, 
                   show_progress_bar=True)
    
    # 获取最佳结果
    best_params = study.best_params
    best_value = study.best_value
    
    # 保存结果
    output_data = {
        'search_config': {
            'weights': args.weights,
            'data': args.data,
            'conf_range': [args.conf_min, args.conf_max],
            'iou_range': [args.iou_min, args.iou_max],
            'n_trials': args.n_trials,
            'algorithm': 'TPE',
            'timestamp': datetime.now().isoformat()
        },
        'best_result': {
            'conf': best_params['conf'],
            'iou': best_params['iou'],
            'mAP': best_value,
            'trial': study.best_trial.number
        },
        'all_trials': objective.trial_results,
        'optimization_history': [
            {
                'trial': t.number,
                'value': t.value,
                'params': t.params
            } for t in study.trials
        ]
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # 打印结果
    print("\n" + "="*80)
    print("  🎯 Bayesian Optimization Complete!")
    print("="*80)
    print(f"\n🏆 Best Parameters:")
    print(f"  Confidence: {best_params['conf']:.6f}")
    print(f"  IoU: {best_params['iou']:.4f}")
    print(f"  mAP@0.5: {best_value:.4f}")
    print(f"  Found at trial: {study.best_trial.number + 1}/{args.n_trials}")
    
    # Top 10结果
    sorted_trials = sorted(objective.trial_results, key=lambda x: x['mAP'], reverse=True)
    print(f"\n📊 Top 10 Results:")
    print(f"{'Rank':<6} {'Trial':<8} {'Conf':<12} {'IoU':<8} {'mAP':<10}")
    print("-" * 56)
    for i, result in enumerate(sorted_trials[:10], 1):
        print(f"{i:<6} {result['trial']+1:<8} {result['conf']:<12.6f} "
              f"{result['iou']:<8.4f} {result['mAP']:<10.4f}")
    
    print(f"\n💾 Results saved to: {args.output}")
    
    # Optuna importance
    try:
        importance = optuna.importance.get_param_importances(study)
        print(f"\n📈 Parameter Importance:")
        for param, imp in importance.items():
            print(f"  {param}: {imp:.4f}")
    except:
        pass
    
    print(f"\n💡 Next steps:")
    print(f"  1. Visualize optimization history:")
    print(f"     python plot_bayesian_search.py --input {args.output}")
    print(f"\n  2. Use best parameters for prediction:")
    print(f"     bash predict_and_convert.sh {args.weights} {best_params['conf']:.6f} {args.device}")
    print()

if __name__ == '__main__':
    main()
