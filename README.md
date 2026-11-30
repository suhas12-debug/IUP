# LiDAR and Camera Fusion for Reliable Obstacle Detection in Software Defined Vehicles

A 3D object detector that keeps working when LiDAR is sparse (16 beams, like a Velodyne VLP-16) or the camera is degraded. A fine-tuned PointPillars LiDAR detector is combined with image evidence from a pretrained YOLO through a small rescoring rule, and the repository also documents a learned camera-LiDAR fusion model that did not help (a negative result, with the bugs we found on the way).

## Problem Statement

Software Defined Vehicles depend on perception that stays reliable in real conditions. Most 3D detectors are trained for one fixed sensor setup, usually a dense 64-beam LiDAR, and their accuracy drops sharply when that setup changes. A cheaper 16-beam LiDAR gives far fewer points, a camera can be blocked or poorly lit, and either sensor can fail on the road.

This project builds a detector that degrades gracefully when the LiDAR is thinned from 64 to 32 to 16 beams or the camera is dark, blurred or blocked, and detects cars, pedestrians and cyclists as 3D bounding boxes. The target platform is a lab buggy fitted with a Velodyne VLP-16 and a RealSense D435 camera.

## Team Members

| Name | USN |
|---|---|
| Pavankumar Bill | 01FE23BEC156 |
| Suhas Bagewadi | 01FE23BEC202 |
| Varun P | 01FE23BEC201 |

## Technologies and Tools

| Area | Tools |
|---|---|
| Deep learning | Python, PyTorch |
| 3D detection framework | OpenPCDet, PointPillars |
| Camera evidence | Ultralytics YOLOv8 (v8x for the study, v8n for the buggy), scikit-learn (rescoring rule) |
| Experimental learned fusion | ResNet-18 encoder, depth head, Lift-Splat BEV, attention fusion with modality dropout and distillation |
| Dataset | KITTI 3D Object Detection |
| Training and evaluation hardware | NVIDIA RTX 2080 Ti workstation, Kaggle GPU notebooks |
| Target hardware | Velodyne VLP-16 LiDAR, Intel RealSense D435 camera, CPU-only PC |
| Deployment (planned) | ONNX export, ROS2 (YOLO + PointPillars) |

## Approach

1. **LiDAR branch:** PointPillars fine-tuned with beam thinning (64, 32, 16 beams) and height-shift augmentation so it tolerates sparse scans from a lower-mounted sensor.
2. **Camera evidence by late fusion:** YOLO runs on the image. Each 3D box is projected into the image, and its overlap with YOLO's car, person and bike boxes, plus its score and distance, goes into a per-class logistic regression (five weights each) that produces the new score. No camera network is trained.
3. **Robustness:** the rescorer is fitted on clean plus degraded (dark, blurred, blocked) images. If the camera is off or unhealthy for the whole run, the original LiDAR scores are used.
4. **Experimental learned fusion (negative result):** a camera branch with Lift-Splat BEV, attention fusion, modality dropout and LiDAR-to-camera distillation. After three fixes it did not improve on LiDAR alone; the code and analysis are kept for reference.

## Results (KITTI validation, 3D AP_R40, Moderate)

**Late fusion with YOLOv8x** (LiDAR only, then with YOLO rescoring):

| Beams | Car | Pedestrian | Cyclist |
|---|---|---|---|
| 64 | 75.7 to 77.0 | 49.1 to 56.8 | 62.1 to 69.4 |
| 32 | 70.3 to 71.3 | 46.0 to 52.2 | 52.3 to 59.0 |
| 16 | 59.8 to 61.1 | 39.7 to 45.0 | 37.7 to 47.1 |

Rescorer fitted on separate halves of the validation set (cross-fitted), so no detection is scored by a model that saw it.

**Degraded camera, 16 beams** (Car / Pedestrian / Cyclist; LiDAR only is 59.8 / 39.7 / 37.7). Rescorer fitted on clean plus degraded images:

| Image | YOLOv8x | YOLOv8n |
|---|---|---|
| Clean | 61.1 / 45.9 / 45.7 | 60.8 / 45.3 / 43.8 |
| Dark | 60.4 / 45.0 / 43.0 | 60.1 / 44.3 / 39.5 |
| Blurred | 59.4 / 41.3 / 37.5 | 59.0 / 41.1 / 37.2 |
| Blocked | 59.8 / 39.9 / 36.9 | 59.8 / 39.9 / 37.2 |

A rescorer fitted on clean images only drops below LiDAR-only on blurred images. Falling back per image (instead of for the whole run) mixes two score scales and hurts; fallback is applied to the whole run.

**Learned fusion (negative result).** A LiDAR-only control with the same training recipe matches the fusion model's LiDAR mode within about one point. With the camera branch added, accuracy is equal or lower (64 beams, Car / Pedestrian / Cyclist): LiDAR mode 75.0 / 57.6 / 60.6, both sensors 72.4 / 52.3 / 61.0, camera only about 0.

Findings along the way: a LayerNorm applied over the modality axis made the fusion output constant; the left-right flip augmentation was not applied to the camera-LiDAR transform (28% depth-consistent points, 99.4% after the fix); the camera BEV was too sparse for a per-cell smoother (a U-Net encoder helped partly but not enough).

**Limits:** the degradations are synthetic and of the types used for fitting; the rescorer was fitted on KITTI validation labels (cross-fitted); everything is evaluated on KITTI, not yet on the buggy's VLP-16.

## Current Progress

**Completed**
- KITTI and OpenPCDet set up; pretrained PointPillars reproduced; accuracy at 32 and 16 beams measured.
- LiDAR fine-tuning with beam thinning and height shift.
- Learned camera-LiDAR fusion built, debugged and evaluated with a fair control (negative result).
- YOLO late fusion evaluated at 64, 32 and 16 beams, with degraded-camera tests and a lightweight YOLOv8n.

**In progress**
- Deployment of the models on hardware.


## Repository Structure

This repository holds only the files we wrote or changed. It is not a full copy of OpenPCDet.

```
README.md
docs/DETECTION_PLAN.md
OpenPCDet/                  # files to copy over a clone of OpenPCDet
  pcdet/models/camera_modules/        # camera branch and fusion (experimental)
  pcdet/models/detectors/pointpillar_fusion.py
  pcdet/datasets/kitti/kitti_dataset.py   # camera loading + flip fix
  tools/cfgs/kitti_models/pointpillar_fusion.yaml, pointpillar_sparse.yaml
irp_results/                # training and evaluation scripts
  train_sparse.py, eval_beams.py, final_table.py, merge_ckpt.py
late_fusion/
  latefuse.py               # YOLO rescoring + KITTI evaluation
  latefuse2.py              # degraded-camera test
  fit_export.py             # fit and export the final rule
  rescore_rule.json         # the exported rule (added when fitted)
diagnostics/
  diag_align.py             # camera-LiDAR alignment test (found the flip bug)
  overfit_camera.py         # camera-path overfit test
kaggle_run/                 # Kaggle runner and kernel builders
```

## Setup and Usage

1. Clone [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), install it, and copy this repository's `OpenPCDet/` folder over it. Download KITTI and generate the info files as in OpenPCDet's `docs/GETTING_STARTED.md`.
2. Fine-tune the LiDAR branch on thinned scans:
   ```bash
   python irp_results/train_sparse.py --cfg_file cfgs/kitti_models/pointpillar_sparse.yaml --batch_size 4 --epochs 20 --extra_tag finetune_sparse
   ```
3. Evaluate LiDAR-only detections at a beam count (saves `result.pkl`):
   ```bash
   MODALITY=lidar python irp_results/eval_beams.py --beams 16 --cfg cfgs/kitti_models/pointpillar_fusion.yaml --ckpt <checkpoint.pth>
   ```
4. Rescore with YOLO and evaluate:
   ```bash
   pip install ultralytics scikit-learn
   python late_fusion/latefuse.py --infos <kitti_infos_val.pkl> --imgdir <training/image_2> --pkl lidar16=<result.pkl> --out lf_out
   ```
5. Degraded-camera test: `python late_fusion/latefuse2.py ...` (same inputs, plus `--models yolov8x.pt yolov8n.pt`).

## Acknowledgements

Built on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and the KITTI dataset.
