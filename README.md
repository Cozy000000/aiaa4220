# AIAA 4220 Object Detection Project - YOLO Implementation

This project uses YOLO models for object detection with hyperparameter optimization and CBAM attention mechanism.

## Project Structure

```
aiaa4220/
├── resource/
│   ├── data/                          # Dataset files
│   │   ├── dataset.yaml               # YOLO dataset configuration
│   │   └── train/val/test.json        # Annotation files
│   ├── yolo/                          # Main YOLO implementation
│   │   ├── train.py                   # Training script
│   │   ├── predict.py                 # Prediction script
│   │   ├── evaluate.py                # Evaluation script
│   │   ├── ensemble_predict.py        # Ensemble prediction
│   │   ├── bayesian_hyperparameter_search.py  # Hyperparameter optimization
│   │   └── yolo12m_cbam.yaml          # YOLO with CBAM configuration
│   └── eval.py                        # Evaluation script
└── README.md
```

## Key Components

### 1. Models Used
- **YOLO v11x**: Base model for object detection
- **YOLO v12x**: Enhanced model variant
- **CBAM Attention**: Convolutional Block Attention Module for improved feature extraction

### 2. Custom Loss Function
- Modified loss function for better detection performance
- Optimized for the specific dataset characteristics

### 3. Hyperparameter Optimization
- `bayesian_hyperparameter_search.py`: Bayesian optimization using Optuna
- Optimizes learning rate, batch size, augmentation parameters, etc.

### 4. Ensemble Prediction
- Combines predictions from multiple models
- Improves robustness and accuracy

## Quick Start

### Training
```bash
cd resource/yolo
python train.py --model yolov12x.pt --cfg yolo12m_cbam.yaml --epochs 50
```

### Hyperparameter Search
```bash
python bayesian_hyperparameter_search.py
```

### Prediction
```bash
python predict.py --weights best.pt --source ../data/images/test
```

## Requirements

- Python 3.8+
- PyTorch
- Ultralytics YOLO
- Optuna (for Bayesian optimization)
- OpenCV
- NumPy

## Notes

- Dataset images and labels are excluded from git due to size
- Model weights (.pt files) are excluded from git
- Training logs and results are gitignored
