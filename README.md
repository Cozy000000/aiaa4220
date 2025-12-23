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

## Python Files Overview

### Core Training & Prediction
- **`train.py`**: Main training script for YOLO models with custom loss function and CBAM
- **`predict.py`**: Generate predictions on test images, supports single model inference
- **`predict_json.py`**: Convert predictions to JSON format for submission
- **`evaluate.py`**: Evaluate model performance on validation/test sets

### Hyperparameter Optimization
- **`bayesian_hyperparameter_search.py`**: Bayesian optimization using Optuna for hyperparameters (learning rate, batch size, augmentation, etc.)
- **`hyperparameter_optimization.py`**: Alternative hyperparameter search implementation
- **`hyperparameter_search.py`**: Grid/random search for hyperparameters
- **`bayesian_optimize_fusion_iou.py`**: Optimize IOU threshold for fusion/NMS

### Ensemble & Voting
- **`ensemble_predict.py`**: Main ensemble prediction script, combines multiple models using voting
- **`ensemble_predict_enhanced.py`**: Enhanced ensemble with weighted voting
- **`ensemble_predict_optimized.py`**: Optimized ensemble with configurable strategies

### Data Preparation & Analysis
- **`prepare_data.py`**: Prepare and validate dataset structure for YOLO training
- **`check_data.py`**: Validate dataset integrity and check annotations
- **`setup_val_test.py`**: Split and prepare validation/test datasets

### Result Analysis & Visualization
- **`compare_predictions.py`**: Compare predictions from different models
- **`compare_training_results.py`**: Compare training metrics across experiments
- **`compare_tta_configs.py`**: Compare test-time augmentation configurations
- **`plot_bayesian_results.py`**: Visualize Bayesian optimization results
- **`plot_bayesian_search.py`**: Plot hyperparameter search progress
- **`plot_hyperparameter_search.py`**: Visualize hyperparameter search space
- **`training_analysis.py`**: Analyze training logs and metrics
- **`view_optimization_results.py`**: View and compare optimization results

### Post-processing & Optimization
- **`safe_postprocess.py`**: Safe post-processing for predictions (NMS, filtering)
- **`simple_filter.py`**: Simple filtering for low-confidence predictions
- **`test_postprocess.py`**: Test different post-processing strategies
- **`grid_search_class_thresholds.py`**: Grid search for class-specific confidence thresholds
- **`test_optimized_params.py`**: Test optimized parameters on validation set

### Training Utilities
- **`resume_training.py`**: Resume training from checkpoint
- **`train_spatial_attention.py`**: Train YOLO with spatial attention mechanisms
- **`monitor_training.py`**: Monitor training progress in real-time
- **`quick_start.py`**: Quick start script for rapid prototyping

### Model Variants
- **`generate_variants.py`**: Generate model architecture variants for experimentation
- **`test_on_val.py`**: Test trained models on validation set

### Installation
- **`install.py`**: Install dependencies and setup environment

## Key Components

### 1. Models Used
- **YOLO v11x**: Base model for object detection
- **YOLO v12x**: Enhanced model variant
- **CBAM Attention**: Convolutional Block Attention Module for improved feature extraction

### 2. Custom Loss Function
- Modified loss function for better detection performance
- Optimized for the specific dataset characteristics

### 3. Hyperparameter Optimization
- Bayesian optimization using Optuna
- Optimizes learning rate, batch size, augmentation parameters, etc.

### 4. Ensemble Prediction
- Combines predictions from multiple models using voting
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
