# DPC-YOLO
DPC-YOLO: A Detection-Head Pruning and Triple-Compensation Lightweight Detector for Steel Surface Defect Detection

## Introduction
Steel surface defect detection is a critical task for intelligent manufacturing quality control. Edge devices require low computational cost and memory usage. Most lightweight YOLO methods focus on channel pruning, while we reduce redundancy from the detection head.

DPC-YOLO is built on YOLOv11n. We remove the P3 detection output branch and retain the P3 feature as auxiliary context input. Three lightweight compensation modules are designed to recover information loss:
- **DetailFuse**: Inject fine-grained texture from high-resolution P3 features
- **ASBlock**: Anisotropic strip convolution for long strip defects on steel surfaces
- **DySample**: Dynamic sampling to reduce detail degradation in upsampling

## Results
| Model     | Dataset   | mAP@0.5 | Params(M) | GFLOPs |
|-----------|-----------|---------|-----------|--------|
| YOLOv11n  | NEU-DET   | 76.9%   | 2.59      | 6.45   |
| DPC-YOLO  | NEU-DET   | 78.8%   | 2.58      | 5.46   |
| YOLOv11n  | GC10-DET  | 69.8%   | 2.59      | 6.45   |
| DPC-YOLO  | GC10-DET  | 71.6%   | 2.58      | 5.46   |
| YOLOv11n  | X-SDD     | 90.4%   | 2.59      | 6.45   |
| DPC-YOLO  | X-SDD     | 92.6%   | 2.58      | 5.46   |

Inference speed: **65.65 FPS on Jetson Orin Nano Super**, model size: 5.26 MB.

## Environment
- Python ≥ 3.8
- PyTorch ≥ 2.5.0
- CUDA ≥ 12.8

