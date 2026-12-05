# Swin-TransKalman (Swin-TK)

Core code of the paper **"Swin-TransKalman: a Kalman-filter decoder for abdominal multi-organ segmentation in CT"**
by Sheng-Wei Chan, Hsin-Jui Pan, Chun-Po Shen, Chia-Min Lin, Yung-Che Wang and Jen-Shiun Chiang
(Tamkang University, Taiwan).

![Swin-TK architecture](assets/architecture.png)

U-shaped segmentation networks merge encoder skip features into the decoder by concatenation, so the balance
between upsampled context and fine detail is fixed after training and identical at every voxel. Swin-TK keeps
the Swin transformer encoder of [SwinUNETR](https://github.com/Project-MONAI/MONAI) and replaces its five
concatenation decoder blocks with **Kalman fusion blocks**. Each block carries a feature state **x** and a
per-voxel, per-channel variance **P** from coarse to fine scales:

1. **predict** the state at the next scale: x⁻ = ConvT(x), P⁻ = softplus(W_P ∗ ↑P) + softplus(q)
2. **observe** the skip features as a noisy measurement: z = W_z ∗ e, R = softplus(W_R ∗ e) + ε
3. **update** with a voxel- and channel-wise Kalman gain: K = P⁻ / (P⁻ + R), x⁺ = x⁻ + K ⊙ (z − x⁻),
   P = (1 − K) ⊙ P⁻
4. **refine**: x = Conv–InstanceNorm–LeakyReLU([x⁺, mean_c P])

The final state gives the segmentation logits, and the final variance a per-voxel log-variance s, read out as
an uncertainty map σ = exp(s/2) in the same forward pass.

## Results

Five-fold cross-validation on the 50 labelled abdominal CT scans of FLARE22 (13 organs), with the same
nnU-Net-style training recipe for both models:

| | SwinUNETR | Swin-TK |
|:--|:--:|:--:|
| Mean Dice (DSC) | 0.8649 | **0.8750** (+1.01 pp, 95% CI 0.53–1.58, Wilcoxon p = 0.0002) |
| Mean normalized surface Dice (NSD) | 0.8917 | **0.9043** (+1.26 pp, 95% CI 0.63–1.98, Wilcoxon p = 0.0004) |
| Parameters | 62.19 M | 62.80 M |
| FLOPs per 96³ patch | 637.0 G | 635.8 G |

Swin-TK was better in 35 of the 50 cases and in all five folds, and it remained better than SwinUNETR trained
with the same deep supervision (+0.60 pp DSC). Its σ map identified misclassified voxels with an AUROC of 0.862,
lower than the softmax entropy of the same network (0.894); σ mainly highlights organ boundaries.

## Code

`swin_tk.py` contains the whole method:

- `KalmanUpBlock`: the Kalman fusion block (Eqs. 1–4 of the paper)
- `SwinTK`: SwinUNETR with the Kalman decoder, the log-variance head and the deep-supervision heads
- `SwinTKLoss`: the training loss (Dice + cross-entropy, deep supervision, uncertainty term; Eqs. 5–6)

```bash
pip install -r requirements.txt      # install PyTorch for your CUDA version first
python swin_tk.py                    # shape self-test
```

`SwinTK` subclasses MONAI's `SwinUNETR` and has the same interface, so it can replace SwinUNETR in an existing
MONAI pipeline:

```python
from swin_tk import SwinTK, SwinTKLoss

model = SwinTK(in_channels=1, out_channels=14, feature_size=48)
criterion = SwinTKLoss()                             # unc_weight=0.1, warmup_epochs=100

# training step (epoch counted from 1)
logits, s, aux = model(x, deep_supervision=True)
loss = criterion(logits, s, aux, y, epoch)

# inference
logits = model(x)                                    # (B, 14, H, W, D), like SwinUNETR
logits, sigma = model(x, return_uncertainty=True)    # uncertainty map sigma = exp(s / 2)
```

Training recipe of the paper: SGD with Nesterov momentum 0.99 and weight decay 3e-5, learning rate 0.01 with
poly decay (power 0.9), 1000 epochs × 250 iterations, batch size 2, 96³ patches, bf16 mixed precision, gradient
clipping at 12; resampling to the median spacing, clipping to the 0.5/99.5 foreground percentiles and z-score
normalisation, nnU-Net-style augmentation; sliding-window inference with 96³ windows and 50% overlap.
Tested with PyTorch 2.6.0 and MONAI 1.5.2.

## Citation

Citation details will be added after publication.

## License and acknowledgements

Apache License 2.0 (see `LICENSE`). Swin-TK builds on the SwinUNETR implementation of
[MONAI](https://github.com/Project-MONAI/MONAI), and the training recipe is adapted from
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet). We thank the FLARE22 organizers for making the dataset publicly
available. This research work is partially supported by the National Science and Technology Council, Taiwan,
under grant number 114-2221-E-032-011.
