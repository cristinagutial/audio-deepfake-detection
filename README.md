# 🎙️ Audio Deepfake Detection — Binary Classification

> Deep Learning Mini-Project | Binary classification of bonafide vs. synthetic speech using LFCC features and a CNN with Channel Attention.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Methodology](#methodology)
- [Submission](#submission)

---

## Overview

This project tackles audio deepfake detection as a binary classification task. Given pre-processed LFCC (Linear Frequency Cepstral Coefficients) features extracted from audio files, the model predicts a score indicating whether the audio is **bonafide (real)** or a **deepfake (synthetic)**.

Performance is evaluated using **Equal Error Rate (EER)** — lower is better.

| Baseline (Random) | Our Model (Dev Set) |
|:-----------------:|:-------------------:|
| EER = 50%         | **EER ≈ 0.20%**     |

---

## Results

| Split      | EER      | AUC    |
|------------|----------|--------|
| Dev Set    | **0.20%**| 0.9999 |

Training was performed on **CPU only** — no GPU required.

---

## Model Architecture

**DeepfakeNet** — a compact CNN with channel attention and several regularization techniques:

```
Input [Batch, 1, 321, T]
    │
    ├── SpecAugment (freq + time masking, training only)
    │
    ├── Conv Block 1: Conv2d(1→32)  + BN + ReLU + MaxPool + Dropout2d
    ├── Conv Block 2: Conv2d(32→64) + BN + ReLU + MaxPool + Dropout2d
    ├── Conv Block 3: Conv2d(64→128)+ BN + ReLU + MaxPool + Dropout2d
    ├── Conv Block 4: Conv2d(128→256)+BN + ReLU + MaxPool + Dropout2d
    │
    ├── Channel Attention (SE-like, avg + max pooling)
    ├── Adaptive Average Pooling → [Batch, 256, 1, 1]
    │
    └── Classifier: Linear(256→128) → BN → ReLU → Dropout
                    Linear(128→64)  → BN → ReLU → Dropout
                    Linear(64→1)    → Logit output
```

### Key Design Choices

| Component | Detail |
|-----------|--------|
| **Loss** | Label Smoothing BCE (`smoothing=0.1`) |
| **Augmentation** | SpecAugment (freq/time masking) + Mixup (`α=0.2`) |
| **Optimizer** | Adam (`lr=5e-4`) with Cosine Annealing LR |
| **Regularization** | Dropout2d + Gradient Clipping (`clip=1.0`) |
| **Inference** | Monte Carlo Dropout (10 passes, averaged) |
| **Features** | LFCC + Δ + ΔΔ → `[321, T]` tensor |

---

## Project Structure

```
audio-deepfake-detection/
│
├── notebooks/
│   ├── model_final.ipynb           # Complete training + inference pipeline
│   ├── model_final_training.ipynb  # Training-only notebook
│   └── model_final_test.ipynb      # Inference + submission generation
│
├── scripts/
│   ├── evaluation.py               # EER calculation script (provided by course)
│   └── generate_submission.py      # Submission file generator (provided by course)
│
├── examples/
│   └── prediction.pkl              # Example prediction file format
│
├── docs/
│   └── methodology.md              # Model description (< 400 words, for final submission)
│
├── data/                           # ⚠️ NOT included — download separately
│   ├── train/
│   │   ├── features.pkl
│   │   └── labels.pkl
│   ├── dev/
│   │   ├── features.pkl
│   │   └── labels.pkl
│   └── test1/
│       └── features.pkl
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/audio-deepfake-detection.git
cd audio-deepfake-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the Data

Download the dataset from the course ILIAS page and extract it into the `data/` directory:

```
data/
├── train/
│   ├── features.pkl
│   └── labels.pkl
├── dev/
│   ├── features.pkl
│   └── labels.pkl
└── test1/
    └── features.pkl
```

### 4. Configure Paths

In `notebooks/model_final.ipynb`, update the `BASE_PATH` variable to point to your local `data/` folder:

```python
BASE_PATH = "path/to/your/data"
```

---

## Usage

### Training

Open and run `notebooks/model_final.ipynb` sequentially (Phases 1–5). The best model weights will be saved as `best_model_improved.pth`.

```bash
jupyter notebook notebooks/model_final.ipynb
```

### Evaluation on Dev Set

Run **Phase 6** of the notebook. This evaluates the saved model on the development set and prints EER + AUC.

Alternatively, use the provided script:

```bash
python scripts/evaluation.py prediction.pkl data/dev/labels.pkl
```

### Inference on Test Set

Run **Phases 7–8** of the notebook. This runs MC Dropout inference and generates `prediction.pkl`.

### Generate Submission File

```bash
python scripts/generate_submission.py data/test1/features.pkl prediction.pkl \
    <Student_ID> <FirstName> <LastName> <Nickname>
```

---

## Methodology

See [`docs/methodology.md`](docs/methodology.md) for the full model description written for the final submission.

**Summary:**

The model treats each audio sample as a 2D spectrogram-like image `[321 features × T frames]` and applies a deep CNN to extract discriminative features. A channel attention module (inspired by Squeeze-and-Excitation networks) helps the model focus on the most informative feature channels. Multiple regularization strategies (SpecAugment, Mixup, Label Smoothing, MC Dropout) prevent overfitting on the training set. At inference time, Monte Carlo Dropout is used to average predictions over 10 stochastic forward passes, improving robustness.

---

## Submission

1. Run inference on the released final test set.
2. Generate the submission `.pkl` via `scripts/generate_submission.py`.
3. Submit on ILIAS before **Feb 9, 8 PM**.

> ⚠️ Do **not** rename the generated `.pkl` file — it is used for automated processing.

---

## Important Dates

| Event | Date |
|-------|------|
| Project Start | January 27 |
| Leaderboard Open | January 29 |
| Final Test Set Release | February 6 |
| **Submission Deadline** | **February 9, 8 PM** |

---

## License

This project was developed as part of a university deep learning course. Code is provided for educational purposes.
