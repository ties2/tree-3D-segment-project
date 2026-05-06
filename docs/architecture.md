# Peren 2.0 — Architecture

## Pipeline Overview

```
┌─────────────┐    ┌──────────────┐    ┌──────────────────┐
│  IDS Stereo  │───▶│  Ingestion   │───▶│  Preprocessing   │
│  Cameras     │    │  & Metadata  │    │  (rectify, resize)│
└─────────────┘    └──────────────┘    └────────┬─────────┘
                                                │
                   ┌────────────────────────────┼────────────────────────┐
                   │                            │                        │
           ┌───────▼────────┐   ┌───────────────▼──────┐   ┌───────────▼────────┐
           │  Branch        │   │  Depth Estimation    │   │  Synthetic Data    │
           │  Segmentation  │   │  (Stereo + Mono)     │   │  Generation        │
           │  (Mask R-CNN)  │   │  (FoundationStereo)  │   │  (Blender/L-sys)   │
           └───────┬────────┘   └───────────────┬──────┘   └────────────────────┘
                   │                            │
           ┌───────▼────────┐                   │
           │  Feature       │                   │
           │  Extraction    │◀──────────────────┘
           │  (skeleton,    │
           │   graph)       │
           └───────┬────────┘
                   │
           ┌───────▼────────────────┐
           │  Cutting Point         │
           │  Detection             │
           │  (GNN + pruning rules) │
           └───────┬────────────────┘
                   │
           ┌───────▼────────┐
           │  3D Output     │
           │  (x, y, z,     │
           │   angle, conf) │
           └────────────────┘
```

## Model Architecture: Option A (Modular)

```
Image → Segmentation Model → Masks
Image → Depth Model        → Depth Map
Masks + Depth + Skeleton   → Cutting Point Model → Cut Coordinates
```

## Model Architecture: Option B (End-to-End, Future)

```
Image → Shared Backbone → Task Head A (Segmentation)
                        → Task Head B (Depth)
                        → Task Head C (Cutting Points)
```

## Data Flow

```
Raw stereo pairs  →  Rectified images  →  Augmented training set
                                       →  Split (70/15/15)
Synthetic renders →  Auto-annotated    →  Mixed training set
```

## Deployment

```
FastAPI service  ←  Trained models (.pt / .onnx)
     │
     ▼
ROS2 node (future)  →  Robotic manipulator
```
