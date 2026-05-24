# YOLOv4 Vehicle Object Detection

**Rochester Institute of Technology · Electrical Engineering and Computing**  
**Sponsor:** MathWorks

Fine-tuned YOLOv4 model for real-time car detection in street-scene imagery, built to perform under diverse environmental conditions — bright, dark, unclear, and distant scenarios — where standard object detectors often fail. The project implements the full pipeline from manual annotation through augmentation, transfer learning, hyperparameter tuning, and evaluation.

> Full paper: [docs/MATHWORKS_YOLOv4_Vehicle_Object_Detection.pdf](docs/MATHWORKS_YOLOv4_Vehicle_Object_Detection.pdf)

---

## Abstract

Object detection is a core computer vision task with direct applications in autonomous vehicles, surveillance systems, and disaster response. This project trains YOLOv4 on a custom vehicle dataset provided by MathWorks, using data processing, augmentation, and iterative training to improve detection accuracy across varied environmental conditions.

The model is trained with transfer learning, hyperparameter tuning, and cross-validation. Performance is measured with mean Average Precision (mAP), detection speed, and standard classification metrics. On the held-out test set, the model achieves **91% precision**, **88% recall**, and an **89% F1 score**, with stable training and validation loss curves indicating strong generalization.

**Keywords:** YOLOv4 · Darknet · object detection · vehicle detection

---

## Results

| Metric | Value |
|--------|-------|
| Precision | 91% |
| Recall | 88% |
| F1 Score | 89% |
| Training Loss | 12% |
| Validation Loss | 15% |

**Confusion matrix (test set)**

| | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | 88 (TP) | 12 (FN) |
| **Actual Negative** | 9 (FP) | — |

Single-class detection — true negatives are not applicable.

Training and validation loss both decreased steadily through training, indicating effective learning without overfitting. A detection video was generated from all 295 source images at **10 FPS**, demonstrating real-time inference across varied lighting and vehicle positions. The primary failure mode is **distant or very small vehicles**.

<p align="center">
  <img src="annotated_images/annotated_1.jpg" alt="Detection output with bounding boxes" width="48%">
  <img src="raw_images/image_00001.jpg" alt="Raw input frame" width="48%">
</p>
<p align="center"><em>Detection output (left) and corresponding raw input (right)</em></p>

**Demo video:** [`vehicle_predictions.mov`](vehicle_predictions.mov)

---

## Motivation

Object detectors degrade in adverse conditions — low light, glare, haze, clutter, and distance — which limits their use in real-world systems. Standard models trained on clean, well-lit data often miss targets when deployed outside controlled environments.

This project addresses that gap by fine-tuning YOLOv4 on a MathWorks-provided dataset of 295 street-scene images covering a wide range of lighting, road conditions, and vehicle placements. The goal is a detector that remains reliable across the environmental variability found in traffic monitoring, surveillance, and autonomous navigation prototypes.

---

## Methodology

### Pipeline

```
MathWorks dataset (295 RGB images)
        │
        ▼
Manual annotation (LabelImg → YOLO .txt labels)
        │
        ▼
Preprocessing & augmentation
(flip, rotate, zoom, crop, brightness, noise → 416×416)
        │
        ▼
Train / Validation / Test split (80% / 10% / 10%)
        │
        ▼
YOLOv4 fine-tuning via Darknet
(transfer learning from yolov4.conv.137)
        │
        ▼
Evaluation (mAP, precision, recall, F1) + real-time demo
```

### YOLOv4 Architecture

YOLOv4 is a single-stage detector that divides each input image into an S × S grid. Each cell predicts bounding boxes and class probabilities in one forward pass.

**Components:**

| Layer | Role |
|-------|------|
| **Backbone** — CSPDarknet53 | Feature extraction from input image |
| **Neck** — SPP + PAN | Multi-scale feature aggregation |
| **Head** | Final bounding box and class prediction |

Each bounding box prediction includes:

- **Objectness score** — probability the box contains an object
- **Class probability** — conditional probability over classes given an object is present
- **Final confidence** — product of objectness and class probability, used during non-maximum suppression (NMS)

**Loss function:**

```
L = L_coord + L_conf + L_class
```

- `L_coord` — bounding box coordinate error (CIoU)
- `L_conf` — objectness prediction error
- `L_class` — classification error

### Training Approach

- **Transfer learning** from pre-trained `yolov4.conv.137` weights
- **Hyperparameter tuning** through prior experiments (see table below)
- **Cross-validation** on the validation split during training
- **Iterative training** with validation every 100 iterations

---

## Dataset

| Property | Detail |
|----------|--------|
| Source | MathWorks (project sponsor / stakeholder) |
| Images | 295 color street-scene frames |
| Content | Varied lighting, road conditions, and car placements |
| Annotation tool | LabelImg (YOLO-format `.txt` output) |
| Augmented set | 590 images after preprocessing |
| Input resolution | 416 × 416 (YOLOv4 standard) |
| Class | Single class — `vehicle` (class ID `0`; paper refers to car detection) |

**Split (paper / reported results)**

| Set | Images | Share |
|-----|--------|-------|
| Training | 236 | 80% |
| Validation | 29 | 10% |
| Test | 29 | 10% |

The prepared `train/`, `val/`, and `test/` directories in this repo were generated by `images.py` using a 60/20/20 split (177 / 59 / 59 images). The metrics above come from the 80/10/10 split documented in the IEEE paper.

**Label format** — one row per object, normalized coordinates:

```
<class_id> <x_center> <y_center> <width> <height>
```

Example from `annotation/labels/image_00001.txt`:

```
0 0.5 0.5 0.6 0.6
```

**Preprocessing & augmentation**

Because the raw dataset is relatively small, augmented variants were generated to reduce overfitting and improve robustness:

- Horizontal flip (orientation invariance; vertical flip excluded — not applicable to street-level scenes)
- Rotation, zoom, and crop
- Brightness adjustment
- Noise injection
- Resize to 416 × 416

---

## Hyperparameters

Selected through prior experiments (Section V-A, paper):

| Parameter | Value |
|-----------|-------|
| Initial learning rate | 0.005 |
| Maximum epochs | 20 |
| Mini-batch size | 16 |
| Validation patience | 10 evaluations |
| Gradient threshold | 100 |
| Objective metric | Mean Average Precision (mAP) |
| Validation frequency | Every 100 iterations |

Additional settings in `yolov4-custom.cfg`:

| Parameter | Value |
|-----------|-------|
| Input size | 416 × 416 |
| Mosaic augmentation | Enabled |
| Loss | CIoU (coordinate) + BCE (confidence + class) |
| Optimizer momentum | 0.949 |
| Weight decay | 0.0005 |
| Max batches | 500,500 |
| Learning rate policy | Step decay at 400k and 450k iterations |

---

## Project Structure

```
.
├── images.py                      # End-to-end pipeline (split, train, validate, test, video)
├── yolov4-custom.cfg              # Custom YOLOv4 config (1 class, 416×416)
├── obj.data / obj.names           # Darknet dataset configuration
├── data/                          # Generated Darknet data files
├── annotation/
│   └── labels/                    # 295 YOLO-format ground-truth labels
├── raw_images/                    # Original 295 source frames
├── processed_images/              # Augmented image set (590 frames)
├── annotated_images/              # Sample outputs with bounding boxes drawn
├── train/  val/  test/            # Split datasets (images/ + labels/)
├── backup/                        # Trained weight checkpoints
├── training_plots/                # Loss and metric visualizations
├── darknet-master/                # Darknet YOLOv4 framework
├── docs/                          # IEEE paper (PDF)
├── vehicle_predictions.mov        # Real-time detection demo (10 FPS)
└── requirements.txt
```

---

## Setup

### Requirements

- Python 3.8+
- CMake, Git, C/C++ compiler (Visual Studio on Windows)
- NVIDIA GPU with CUDA recommended for training

```bash
pip install -r requirements.txt
```

| Package | Purpose |
|---------|---------|
| OpenCV | Image I/O and video generation |
| NumPy | Array operations |
| Matplotlib | Training loss plots |
| scikit-learn | Precision, recall, F1, accuracy |

### Build Darknet

Darknet is included under `darknet-master/`.

**Windows:**

```powershell
cd darknet-master
.\build.ps1 -DisableInteractive -UseVCPKG -EnableOPENCV -DoNotDeleteBuildFolder
```

**Linux / macOS:** follow the [upstream Darknet build guide](https://github.com/AlexeyAB/darknet#how-to-compile-on-linux).

### Pre-trained Weights

Download into `darknet-master/` (excluded from git — ~256 MB each):

```bash
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.conv.137
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
```

| File | Purpose |
|------|---------|
| `yolov4.conv.137` | Transfer-learning starting weights |
| `yolov4.weights` | Full COCO pre-trained model (optional) |

---

## Usage

### Run the full pipeline

```bash
python images.py
```

`images.py` handles dataset file generation, Darknet configuration, training, validation (mAP@0.50), optional video export, and batch inference.

### Train manually

```bash
cd darknet-master
./darknet detector train ../data/obj.data ../yolov4-custom.cfg yolov4.conv.137 -dont_show -map
```

Checkpoints save to `backup/` every 1,000 iterations.

### Evaluate (mAP)

```bash
./darknet detector map ../data/obj.data ../yolov4-custom.cfg ../backup/yolov4_final.weights
```

### Run inference on a single image

```bash
./darknet detector test ../data/obj.data ../yolov4-custom.cfg ../backup/yolov4_final.weights path/to/image.jpg
```

### Monitor training loss

```python
from images import monitor_training
monitor_training("darknet-master/training_log.txt")
```

---

## Discussion

The fine-tuned model performs well in standard and challenging environments — varied lighting, cluttered backgrounds, and partially occluded vehicles. Detection runs in real time at 10 FPS across the full image sequence.

**Strengths**
- High precision (91%) with strong recall (88%)
- Stable convergence — training loss (12%) and validation loss (15%) both decrease without a significant overfitting gap
- Real-time inference suitable for traffic monitoring and surveillance prototypes

**Limitations**
- Distant or very small vehicles are frequently missed
- Single-class design — no vehicle type differentiation
- Dataset size (295 source images) limits the performance ceiling

**Future work**
- Deploy on edge hardware for autonomous vehicle and traffic monitoring applications
- Expand the dataset with more distant-vehicle examples
- Apply model pruning to improve inference speed while preserving accuracy

---

## Team

| Author | Contribution |
|--------|-------------|
| Mohammed Abu Mustafa | Literature review, paper, annotations, model training, poster |
| Yousef Khalifa | Literature review, preprocessing, model training |
| Majd Abo Kalam | Literature review, preprocessing, model training |
| Charbel Mezawi | Literature review, annotation, poster and presentation, paper |
| Anwar Abueida | Literature review, model training, parameter analysis, paper |
| Zahra Hijazi | Literature review, model training, presentation, paper |
| Jinane Mounsef | Co-author |

**Institution:** Rochester Institute of Technology — Electrical Engineering and Computing  
**Sponsor:** MathWorks

---

## Citation

```bibtex
@inproceedings{abumustafa2025yolov4,
  title     = {YOLOv4 Vehicle Object Detection},
  author    = {Abu Mustafa, Mohammed and Khalifa, Yousef and Abo Kalam, Majd
               and Mezawi, Charbel and Abueida, Anwar and Hijazi, Zahra
               and Mounsef, Jinane},
  institution = {Rochester Institute of Technology},
  year      = {2025},
  note      = {MathWorks-sponsored capstone project}
}
```

---

## License

- **Project code** (`images.py`, configs, pipeline scripts): MIT License
- **Darknet** (`darknet-master/`): see [darknet-master/LICENSE](darknet-master/LICENSE)
- **Dataset images:** provided by MathWorks for academic use — verify redistribution terms before publishing raw images

---

## Acknowledgments

MathWorks for providing the dataset and project sponsorship. Alexey Bochkovskiy and the Darknet community for YOLOv4. Rochester Institute of Technology faculty and advisors.
