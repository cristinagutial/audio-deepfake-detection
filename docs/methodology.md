# Methodology — Audio Deepfake Detection

## Model Architecture

The proposed model, **DeepfakeNet**, is a convolutional neural network (CNN) designed to classify audio samples as either bonafide or deepfake based on pre-extracted LFCC (Linear Frequency Cepstral Coefficients) features concatenated with their first and second derivatives (delta and delta-delta), resulting in a `[321, T]` feature tensor per sample.

Each feature map is treated as a single-channel 2D image `[1, 321, T]`, allowing the model to learn both spectral and temporal patterns jointly via 2D convolutions.

## Feature Extraction

Features were provided as pre-processed tensors of shape `[321, T]`, representing LFCC + Δ + ΔΔ coefficients over variable-length time frames. Variable-length sequences are handled by zero-padding within each batch using a custom `pad_collate_fn`.

## Network Design

The encoder consists of **four convolutional blocks**, each with: `Conv2d → BatchNorm2d → ReLU → MaxPool2d(2×2) → Dropout2d`. Channel widths follow a doubling pattern: `1 → 32 → 64 → 128 → 256`.

A **Channel Attention** module (inspired by Squeeze-and-Excitation networks) is applied after the encoder. It computes both average- and max-pooled channel descriptors, passes them through a shared MLP, and recalibrates feature channels multiplicatively — allowing the model to focus on the most discriminative spectral patterns.

Global features are aggregated via **Adaptive Average Pooling** to a `[Batch, 256, 1, 1]` tensor, followed by a three-layer fully connected classifier outputting a single logit.

## Training Strategy

- **Loss:** Label Smoothing BCE (`smoothing=0.1`) to reduce overconfidence.
- **Data Augmentation:** SpecAugment (random frequency and time masking) applied with 30% probability during training; Mixup (`α=0.2`) applied stochastically to interpolate samples and labels.
- **Optimizer:** Adam (`lr=5×10⁻⁴`) with Cosine Annealing LR scheduler over 50 epochs.
- **Regularization:** Dropout2d in convolutional blocks; gradient clipping at norm 1.0.
- **Best model selection:** Saved checkpoint based on minimum validation loss.

## Inference

At test time, **Monte Carlo Dropout** is employed: dropout layers are kept active and 10 stochastic forward passes are averaged. This ensemble effect improves calibration and robustness against distribution shift.

## Results

| Split | EER | AUC |
|-------|-----|-----|
| Dev Set | **0.20%** | **0.9999** |
