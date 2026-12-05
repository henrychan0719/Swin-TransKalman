"""
Swin-TransKalman (Swin-TK): SwinUNETR with a Kalman-filter decoder.

  - Encoder: the Swin transformer encoder and residual skip blocks of MONAI's SwinUNETR (unchanged).
  - Decoder: the five concatenation blocks are replaced by Kalman fusion blocks that carry a
    feature state x and a per-voxel, per-channel variance P from 1/32 to full resolution.
  - Outputs: segmentation logits and a per-voxel log-variance s; the uncertainty map is
    sigma = exp(s / 2).

Same interface as SwinUNETR:  model(x) -> logits (B, C, H, W, D)
    model(x, return_logvar=True)        -> (logits, s)          used by the uncertainty loss
    model(x, return_uncertainty=True)   -> (logits, sigma)      used for visualisation
    model(x, deep_supervision=True)     -> (logits, s, [aux_1/2, aux_1/4, aux_1/8])   training only

The filter is a differentiable, diagonal Kalman filter: the covariance transition is learned
(in the spirit of KalmanNet), which keeps the decoder trainable and cheap inside a deep network.

SwinTKLoss is the training loss of the paper: Dice + cross-entropy on the main output, deep supervision on
the 1/2, 1/4 and 1/8 outputs, and the uncertainty term that trains s to predict each voxel's error.

Shape self-test:  python swin_tk.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceCELoss
from monai.networks.nets import SwinUNETR


class KalmanUpBlock(nn.Module):
    """One Kalman fusion block: predict (upsample) -> observe (skip features) -> update (gain)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        # State transition: upsample the coarse state to the finer scale (2x2x2 transposed conv)
        self.up_state = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        # Channel transition of the variance (spatial upsampling is done by interpolation)
        self.P_transition = nn.Conv3d(in_ch, out_ch, kernel_size=1)
        # Learned process noise q (one value per channel, made positive by softplus)
        self.raw_Q = nn.Parameter(torch.zeros(1, out_ch, 1, 1, 1))
        # Measurement z and measurement noise R, both computed from the skip features
        self.to_meas = nn.Conv3d(skip_ch, out_ch, kernel_size=3, padding=1)
        self.to_rawR = nn.Conv3d(skip_ch, out_ch, kernel_size=3, padding=1)
        # Refinement after the update; receives the channel-mean variance as an extra input
        self.refine = nn.Sequential(
            nn.Conv3d(out_ch + 1, out_ch, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, P: torch.Tensor, skip: torch.Tensor):
        # Prediction and measurement convolutions (may run under bf16 autocast)
        x_pred = self.up_state(x)                                   # x^-
        z = self.to_meas(skip)                                      # z
        rawR = self.to_rawR(skip)
        P_up = F.interpolate(P, size=x_pred.shape[2:], mode="trilinear", align_corners=False)
        Ptrans = self.P_transition(P_up)

        # Numerically sensitive filter equations: always in fp32 (bf16 can produce NaN here)
        with torch.autocast(device_type=x.device.type, enabled=False):
            P_pred = F.softplus(Ptrans.float()) + F.softplus(self.raw_Q.float())   # P^- (incl. process noise)
            R = F.softplus(rawR.float()) + 1e-4                                    # R > 0
            xp, zf = x_pred.float(), z.float()
            K = P_pred / (P_pred + R)                 # Kalman gain, element-wise (no matrix inverse)
            x_upd = xp + K * (zf - xp)                # x^+ = x^- + K (z - x^-)
            P_upd = (1.0 - K) * P_pred                # P = (1 - K) P^-

        # Feed the variance back into the decoder: channel-mean variance as an extra channel
        unc_ch = P_upd.mean(dim=1, keepdim=True).to(x_pred.dtype)
        x_out = self.refine(torch.cat([x_upd.to(x_pred.dtype), unc_ch], dim=1))
        return x_out, P_upd                            # P is carried on in fp32 for stability


class SwinTK(SwinUNETR):
    """Swin encoder + Kalman fusion decoder + log-variance (uncertainty) head."""

    def __init__(self, in_channels: int, out_channels: int, feature_size: int = 48,
                 use_checkpoint: bool = True, spatial_dims: int = 3, **kw):
        base_kwargs = dict(in_channels=in_channels, out_channels=out_channels,
                           feature_size=feature_size, use_checkpoint=use_checkpoint,
                           spatial_dims=spatial_dims, **kw)
        try:
            super().__init__(**base_kwargs)
        except TypeError:  # older MONAI versions require img_size
            super().__init__(img_size=(96, 96, 96), **base_kwargs)

        fs = feature_size
        # Remove the concatenation decoder of SwinUNETR
        for name in ["decoder1", "decoder2", "decoder3", "decoder4", "decoder5"]:
            if hasattr(self, name):
                delattr(self, name)

        # Kalman decoder: 1/32 -> 1/16 -> 1/8 -> 1/4 -> 1/2 -> 1
        self.kdec5 = KalmanUpBlock(16 * fs, 8 * fs, 8 * fs)   # skip = Swin hidden state 3
        self.kdec4 = KalmanUpBlock(8 * fs, 4 * fs, 4 * fs)    # skip = enc3
        self.kdec3 = KalmanUpBlock(4 * fs, 2 * fs, 2 * fs)    # skip = enc2
        self.kdec2 = KalmanUpBlock(2 * fs, 1 * fs, 1 * fs)    # skip = enc1
        self.kdec1 = KalmanUpBlock(1 * fs, 1 * fs, 1 * fs)    # skip = enc0

        self.init_P = nn.Conv3d(16 * fs, 16 * fs, kernel_size=1)  # initial variance, from the bottleneck
        self.logvar_out = nn.Conv3d(1 * fs, 1, kernel_size=1)     # per-voxel log-variance s

        # Deep-supervision heads (training only; not called at inference, so no inference cost)
        self.ds_out4 = nn.Conv3d(4 * fs, out_channels, kernel_size=1)   # 1/8
        self.ds_out3 = nn.Conv3d(2 * fs, out_channels, kernel_size=1)   # 1/4
        self.ds_out2 = nn.Conv3d(1 * fs, out_channels, kernel_size=1)   # 1/2
        # self.out (fs -> out_channels) is SwinUNETR's own output convolution

    def forward(self, x_in: torch.Tensor, return_uncertainty: bool = False,
                return_logvar: bool = False, deep_supervision: bool = False):
        normalize = getattr(self, "normalize", True)
        hs = self.swinViT(x_in, normalize)          # features at five scales
        enc0 = self.encoder1(x_in)
        enc1 = self.encoder2(hs[0])
        enc2 = self.encoder3(hs[1])
        enc3 = self.encoder4(hs[2])
        bott = self.encoder10(hs[4])                # bottleneck (16 * fs channels)

        # Initial state and variance
        P = F.softplus(self.init_P(bott).float())   # P_5 starts in fp32
        x = bott

        # Kalman fusion, coarse to fine (skips: hs[3], enc3, enc2, enc1, enc0)
        x, P = self.kdec5(x, P, hs[3])
        x, P = self.kdec4(x, P, enc3);  d4 = x      # 1/8
        x, P = self.kdec3(x, P, enc2);  d3 = x      # 1/4
        x, P = self.kdec2(x, P, enc1);  d2 = x      # 1/2
        x, P = self.kdec1(x, P, enc0)

        logits = self.out(x)
        s = self.logvar_out(P)                      # log-variance from the propagated variance
        if deep_supervision:                        # training: main output + three auxiliary scales
            aux = [self.ds_out2(d2), self.ds_out3(d3), self.ds_out4(d4)]
            return logits, s, aux
        if return_logvar:
            return logits, s                        # for the uncertainty (likelihood) loss
        if return_uncertainty:
            return logits, torch.exp(0.5 * s)       # sigma, for visualisation
        return logits


KalmanSwinUNETR = SwinTK   # alias (older name)


class SwinTKLoss(nn.Module):
    """Training loss of Swin-TK:

        L = L_DCE(logits, y) + sum_k w_k L_DCE(aux_k, y_k) + lambda(t) L_sigma
        L_sigma = mean_v( exp(-s_v) c_v + s_v / 2 )

    L_DCE is soft Dice + cross-entropy, aux_k are the 1/2, 1/4, 1/8 outputs with weights 0.5, 0.25, 0.125 and
    y_k the labels downsampled by nearest-neighbour interpolation. c_v is the voxel-wise cross-entropy of the
    main output, treated as a constant, and s is clamped to [-3, 3], so exp(s) learns to predict each voxel's
    own error. lambda(t) = unc_weight * min(1, t / warmup_epochs) for epoch t (counted from 1).

    Usage:  logits, s, aux = model(x, deep_supervision=True);  loss = criterion(logits, s, aux, y, epoch)
    """

    def __init__(self, unc_weight: float = 0.1, warmup_epochs: int = 100, ds_weights=(0.5, 0.25, 0.125)):
        super().__init__()
        self.dice_ce = DiceCELoss(to_onehot_y=True, softmax=True)
        self.unc_weight, self.warmup_epochs, self.ds_weights = unc_weight, warmup_epochs, tuple(ds_weights)

    def forward(self, logits, s, aux, labels, epoch: int):
        logits, s = logits.float(), s.float().clamp(-3, 3)
        seg = self.dice_ce(logits, labels)
        for w, a in zip(self.ds_weights, aux):         # auxiliary outputs vs. downsampled labels
            lab_s = F.interpolate(labels.float(), size=a.shape[2:], mode="nearest")
            seg = seg + w * self.dice_ce(a.float(), lab_s)
        ce = F.cross_entropy(logits, labels.squeeze(1).long(), reduction="none").detach()
        s2 = s.squeeze(1)
        unc = (torch.exp(-s2) * ce + 0.5 * s2).mean()
        lam = self.unc_weight * min(1.0, epoch / max(1, self.warmup_epochs))
        return seg + lam * unc


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = SwinTK(in_channels=1, out_channels=14, feature_size=48, use_checkpoint=False, spatial_dims=3).to(dev)
    x = torch.randn(1, 1, 96, 96, 96, device=dev)
    m.eval()
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
        y = m(x)
        yl, unc = m(x, return_uncertainty=True)
        yl2, s = m(x, return_logvar=True)
    print("logits shape     :", tuple(y.shape))       # expected (1, 14, 96, 96, 96)
    print("uncertainty shape:", tuple(unc.shape))     # expected (1, 1, 96, 96, 96)
    print("logvar shape     :", tuple(s.shape))       # expected (1, 1, 96, 96, 96)
    n_ds = sum(p.numel() for n, p in m.named_parameters() if n.startswith("ds_out"))
    n_inf = sum(p.numel() for p in m.parameters()) - n_ds
    print(f"params (M)       : {n_inf / 1e6:.2f} at inference "
          f"(+{n_ds / 1e3:.1f} k in deep-supervision heads used only in training)")
    ok = tuple(y.shape) == (1, 14, 96, 96, 96) and tuple(s.shape) == (1, 1, 96, 96, 96)
    print("OK" if ok else "!! shape mismatch")
