"""
EEGNet (Lawhern et al., 2018) in PyTorch for Multi-Channel EEG Classification (OpenNeuro ds004504),
with Subject-Independent training loop, Mixed-Precision GPU acceleration, and Integrated Gradients XAI.
"""

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class ConstrainedConv2d(nn.Conv2d):
    """Conv2d with max-norm kernel weight constraint along output channels."""
    def __init__(self, *args, max_norm=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        if self.max_norm is not None:
            with torch.no_grad():
                w = self.weight.data
                norm = w.norm(2, dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
                desired = norm.clamp(max=self.max_norm)
                self.weight.data.mul_(desired / norm)
        return super().forward(x)


class ConstrainedLinear(nn.Linear):
    """Linear layer with max-norm weight constraint."""
    def __init__(self, *args, max_norm=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        if self.max_norm is not None:
            with torch.no_grad():
                w = self.weight.data
                norm = w.norm(2, dim=1, keepdim=True).clamp(min=1e-8)
                desired = norm.clamp(max=self.max_norm)
                self.weight.data.mul_(desired / norm)
        return super().forward(x)


class EEGNet(nn.Module):
    """
    EEGNet (Lawhern et al., 2018) adapted for resting-state 19-ch EEG at 125 Hz (4 s = 500 samples).
    Uses Temporal Conv2d (kernel=63 ~ 0.5 s for Delta/Theta/Alpha resolution)
    + Depthwise Spatial Conv2d (19x1) + Separable Conv2d (kernel=15).
    """
    def __init__(self, n_channels=19, n_samples=500, n_classes=3, F1=16, D=2, F2=32, kernel_length=63, dropout=0.5):
        super().__init__()
        self.F1 = F1
        self.D = D
        self.F2 = F2

        # Block 1: Temporal Conv -> Depthwise Spatial Conv
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial_conv = nn.Sequential(
            ConstrainedConv2d(F1, F1 * D, kernel_size=(n_channels, 1), groups=F1, bias=False, max_norm=1.0),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )

        # Block 2: Separable Conv (Depthwise temporal + Pointwise)
        self.separable_conv = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 15), padding=(0, 7), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )

        # Compute flattened feature dimension dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat_dim = self._forward_features(dummy).shape[1]

        self.classifier = ConstrainedLinear(feat_dim, n_classes, max_norm=0.25)

    def _forward_features(self, x):
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.separable_conv(x)
        return x.flatten(1)

    def forward(self, x):
        return self.classifier(self._forward_features(x))

    def get_spatial_filter_importance(self):
        """Return normalized L2 importance of learned Depthwise Spatial weights per electrode (C,)."""
        w = self.spatial_conv[0].weight.detach().cpu().numpy()  # (F1*D, 1, C, 1)
        w = np.abs(w[:, 0, :, 0])  # (F1*D, C)
        imp = np.mean(w, axis=0)
        return imp / (np.max(imp) + 1e-12)


class MemmapEEGDataset(Dataset):
    """Low-RAM PyTorch Dataset backed by a float16 array/memmap of standardized epochs."""
    def __init__(self, data_arr, labels, augment=False):
        self.data_arr = data_arr
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.data_arr[i].astype(np.float32)  # (C, T)
        if self.augment:
            shift = np.random.randint(-50, 51)
            if shift != 0:
                x = np.roll(x, shift, axis=-1)
            if np.random.rand() < 0.5:
                x = x + np.random.normal(0.0, 0.05, size=x.shape).astype(np.float32)
            if np.random.rand() < 0.5:
                scale = np.random.uniform(0.9, 1.1)
                x = x * np.float32(scale)
        return torch.from_numpy(x[np.newaxis, :, :]), torch.tensor(self.labels[i], dtype=torch.long)


def train_eegnet_fold(
    mmap_arr,
    train_idx,
    y_train,
    val_idx,
    y_val,
    val_subjects,
    n_classes=3,
    epochs=25,
    batch_size=256,
    lr=1.5e-3,
    weight_decay=1e-2,
    patience=7,
    seed=42,
    device=None,
):
    """
    Train EEGNet on a single CV fold with subject-level validation early stopping.
    Slices fold float16 data into contiguous RAM (~800 MB) for fast zero-seek GPU training.
    Returns (best_model, history_dict).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    n_channels, n_samples = mmap_arr.shape[-2], mmap_arr.shape[-1]
    model = EEGNet(n_channels=n_channels, n_samples=n_samples, n_classes=n_classes).to(device)

    # Inverse-frequency class weights to handle class imbalance (36/23/29)
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    weights = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    # Zero-copy GPU staging: if mmap_arr is already a GPU tensor (N, 1, C, T), index directly on GPU!
    use_amp = device.type == "cuda"
    pre_on_gpu = isinstance(mmap_arr, torch.Tensor)
    stage_on_gpu = pre_on_gpu or (use_amp and (torch.cuda.get_device_properties(device).total_memory >= 3_000_000_000))

    if pre_on_gpu:
        tr_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
        va_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
        y_tr_t = torch.as_tensor(y_train, dtype=torch.long, device=device)
        y_va_t = torch.as_tensor(y_val, dtype=torch.long, device=device)
    else:
        x_tr_f16 = np.ascontiguousarray(mmap_arr[train_idx])
        x_va_f16 = np.ascontiguousarray(mmap_arr[val_idx])
        if stage_on_gpu:
            x_tr_t = torch.from_numpy(x_tr_f16).unsqueeze(1).to(device)
            x_va_t = torch.from_numpy(x_va_f16).unsqueeze(1).to(device)
            y_tr_t = torch.from_numpy(y_train).long().to(device)
            y_va_t = torch.from_numpy(y_val).long().to(device)
            del x_tr_f16, x_va_f16

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_subj_acc": []}
    uniq_val_subjs = np.unique(val_subjects)
    n_tr = len(y_train)
    n_va = len(y_val)

    for ep in range(epochs):
        model.train()
        if stage_on_gpu:
            perm = torch.randperm(n_tr, device=device)
        else:
            perm = np.random.permutation(n_tr)
        tr_loss_t = torch.zeros(1, device=device)
        for start in range(0, n_tr, batch_size):
            b_idx = perm[start : start + batch_size]
            if pre_on_gpu:
                xb = mmap_arr[tr_idx_t[b_idx]].float()
                yb = y_tr_t[b_idx]
            elif stage_on_gpu:
                xb = x_tr_t[b_idx].float()
                yb = y_tr_t[b_idx]
            else:
                xb = torch.from_numpy(x_tr_f16[b_idx].astype(np.float32)[:, np.newaxis, :, :]).to(device)
                yb = torch.from_numpy(y_train[b_idx]).long().to(device)

            shift = int(np.random.randint(-25, 26))
            if shift != 0:
                xb = torch.roll(xb, shifts=shift, dims=-1)
            if np.random.rand() < 0.7:
                xb = xb + torch.randn_like(xb) * 0.05
            if np.random.rand() < 0.5:
                scale = 0.9 + 0.2 * torch.rand((xb.size(0), 1, 1, 1), device=device)
                xb = xb * scale

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss_t += loss.detach() * len(b_idx)
        tr_loss_sum = float(tr_loss_t.item())
        scheduler.step()

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_probs_list = []
        with torch.no_grad():
            for start in range(0, n_va, 512):
                if pre_on_gpu:
                    xb = mmap_arr[va_idx_t[start : start + 512]].float()
                    yb = y_va_t[start : start + 512]
                elif stage_on_gpu:
                    xb = x_va_t[start : start + 512].float()
                    yb = y_va_t[start : start + 512]
                else:
                    xb = torch.from_numpy(x_va_f16[start : start + 512].astype(np.float32)[:, np.newaxis, :, :]).to(device)
                    yb = torch.from_numpy(y_val[start : start + 512]).long().to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                val_loss_sum += loss.item() * len(yb)
                val_probs_list.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())

        tr_loss = tr_loss_sum / max(n_tr, 1)
        val_loss = val_loss_sum / max(n_va, 1)
        val_probs = np.concatenate(val_probs_list, axis=0)

        correct_s = 0
        for s in uniq_val_subjs:
            sm = val_subjects == s
            pred_s = int(np.argmax(val_probs[sm].mean(axis=0)))
            true_s = int(y_val[sm][0])
            if pred_s == true_s:
                correct_s += 1
        val_subj_acc = correct_s / len(uniq_val_subjs)

        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(val_loss))
        history["val_subj_acc"].append(float(val_subj_acc))

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if not pre_on_gpu:
        if stage_on_gpu:
            del x_tr_t, x_va_t, y_tr_t, y_va_t
            torch.cuda.empty_cache()
        else:
            del x_tr_f16, x_va_f16
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_eegnet_proba(model, mmap_arr, indices, batch_size=512, device=None):
    """Predict class probabilities for specified epoch indices."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    pre_on_gpu = isinstance(mmap_arr, torch.Tensor)
    probs = []
    use_amp = device.type == "cuda"
    if pre_on_gpu:
        idx_t = torch.as_tensor(indices, dtype=torch.long, device=device)
        for start in range(0, len(indices), batch_size):
            xb = mmap_arr[idx_t[start : start + batch_size]].float()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    else:
        x_f16 = np.ascontiguousarray(mmap_arr[indices])
        for start in range(0, len(indices), batch_size):
            xb = torch.from_numpy(x_f16[start : start + batch_size].astype(np.float32)[:, np.newaxis, :, :]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        del x_f16
    return np.concatenate(probs, axis=0)


def compute_integrated_gradients_channels(model, epochs_batch, target_class=0, steps=20, device=None):
    """
    Compute Integrated Gradients attribution per electrode channel (19,)
    for a batch of epochs (B, 1, C, T) relative to zero baseline.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    x = torch.tensor(epochs_batch, dtype=torch.float32, device=device)
    baseline = torch.zeros_like(x)
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=device)[1:]

    total_grad = torch.zeros_like(x)
    for alpha in alphas:
        inp = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
        logits = model(inp)
        score = logits[:, target_class].sum()
        grad = torch.autograd.grad(score, inp)[0]
        total_grad += grad.detach()

    ig = (x - baseline) * (total_grad / steps)  # (B, 1, C, T)
    ch_attr = ig.abs().mean(dim=(0, 1, 3)).cpu().numpy()  # (C,)
    return ch_attr / (np.max(ch_attr) + 1e-12)


class HybridEEGNetFusion(nn.Module):
    """
    Dual-Branch Deep Learning Architecture (PyTorch):
      - Branch 1: EEGNet (Temporal Conv2D + Depthwise Spatial Conv2D + Separable Conv2D)
                  on raw 19-ch EEG (1 x 19 x 500 @ 125 Hz)
      - Branch 2: Residual Gated Feature Network (ResMLP + Gate) on 275 multi-domain DSP features
      - Cross-Modal Gated Attention Fusion Head
    """
    def __init__(self, n_channels=19, n_samples=500, n_dsp=275, n_classes=3, F1=8, D=2, F2=16, dropout=0.5):
        super().__init__()
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 63), padding=(0, 31), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial_conv = nn.Sequential(
            ConstrainedConv2d(F1, F1 * D, kernel_size=(n_channels, 1), groups=F1, bias=False, max_norm=1.0),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.separable_conv = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 15), padding=(0, 7), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        self.eeg_proj = nn.Sequential(
            nn.Linear(F2 * 2, 32),
            nn.BatchNorm1d(32),
            nn.ELU(),
        )

        # Branch 2: Residual Gated Encoder for multi-domain DSP features
        self.dsp_in = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(n_dsp, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.dsp_res = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
        )
        self.dsp_gate = nn.Sequential(nn.Linear(128, 128), nn.Sigmoid())
        self.dsp_proj = nn.Sequential(nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU())

        self.fusion_gate = nn.Sequential(nn.Linear(96, 96), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(96, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(32, n_classes),
        )

    def forward(self, x_eeg, x_dsp):
        h = self.separable_conv(self.spatial_conv(self.temporal_conv(x_eeg)))
        h_pool = torch.cat([h.mean(dim=-1).squeeze(-1), h.std(dim=-1).squeeze(-1)], dim=1)
        z_eeg = self.eeg_proj(h_pool)

        d0 = self.dsp_in(x_dsp)
        d = d0 + self.dsp_res(d0) * self.dsp_gate(d0)
        z_dsp = self.dsp_proj(d)

        z = torch.cat([z_eeg, z_dsp], dim=1)
        z = z * self.fusion_gate(z)
        return self.classifier(z)

    def get_spatial_filter_importance(self):
        """Return normalized importance of learned Depthwise Spatial Conv2D weights per electrode (19,)."""
        w = self.spatial_conv[0].weight.detach().cpu().numpy()  # (F1*D, 1, C, 1)
        imp = np.mean(np.abs(w[:, 0, :, 0]), axis=0)
        return imp / (np.max(imp) + 1e-12)


def train_hybrid_eegnet_fold(
    eeg_tensor,
    x_dsp_tr,
    train_idx,
    y_train,
    n_classes=3,
    epochs=18,
    batch_size=256,
    lr=1.5e-3,
    weight_decay=5e-2,
    seed=42,
    device=None,
):
    """
    Train HybridEEGNetFusion on 100% of training subjects in a CV fold using
    Mixup + CosineAnnealingLR + Label Smoothing + Inverse Class Weights.
    `x_dsp_tr` must be already StandardScaler-fitted strictly on the training fold!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    n_channels, n_samples = eeg_tensor.shape[-2], eeg_tensor.shape[-1]
    model = HybridEEGNetFusion(n_channels, n_samples, x_dsp_tr.shape[1], n_classes).to(device)

    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    weights = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.08)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    use_amp = device.type == "cuda"
    pre_on_gpu = isinstance(eeg_tensor, torch.Tensor)
    tr_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    d_tr_t = torch.from_numpy(np.ascontiguousarray(x_dsp_tr, dtype=np.float32)).to(device)
    y_tr_t = torch.as_tensor(y_train, dtype=torch.long, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_tr = len(train_idx)
    history = {"train_loss": []}

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        loss_acc = torch.zeros(1, device=device)
        for start in range(0, n_tr, batch_size):
            bi = perm[start : start + batch_size]
            if pre_on_gpu:
                xb = eeg_tensor[tr_idx_t[bi]].float()
            else:
                xb = torch.from_numpy(eeg_tensor[train_idx[bi.cpu().numpy()]].astype(np.float32)[:, np.newaxis, :, :]).to(device)
            db = d_tr_t[bi]
            yb = y_tr_t[bi]

            if np.random.rand() < 0.6:
                lam = float(np.random.beta(0.4, 0.4))
                rp = torch.randperm(len(bi), device=device)
                xb = lam * xb + (1.0 - lam) * xb[rp]
                db = lam * db + (1.0 - lam) * db[rp]
                yb2 = yb[rp]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(xb, db)
                    loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, yb2)
            else:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(xb, db), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_acc += loss.detach() * len(bi)
        scheduler.step()
        history["train_loss"].append(float(loss_acc.item() / max(n_tr, 1)))

    del d_tr_t, y_tr_t, tr_idx_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, history


@torch.no_grad()
def predict_hybrid_proba(model, eeg_tensor, x_dsp_te, test_idx, batch_size=512, device=None):
    """Predict class probabilities for HybridEEGNetFusion."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    use_amp = device.type == "cuda"
    pre_on_gpu = isinstance(eeg_tensor, torch.Tensor)
    d_te_t = torch.from_numpy(np.ascontiguousarray(x_dsp_te, dtype=np.float32)).to(device)
    idx_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)

    probs = []
    for start in range(0, len(test_idx), batch_size):
        if pre_on_gpu:
            xb = eeg_tensor[idx_t[start : start + batch_size]].float()
        else:
            xb = torch.from_numpy(eeg_tensor[test_idx[start : start + batch_size]].astype(np.float32)[:, np.newaxis, :, :]).to(device)
        db = d_te_t[start : start + batch_size]
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(xb, db)
        probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    del d_te_t, idx_t
    return np.concatenate(probs, axis=0)


def compute_ig_hybrid_channels(model, eeg_batch, dsp_batch, target_class=0, steps=16, device=None):
    """
    Compute Integrated Gradients attribution per electrode channel (19,)
    on the EEG waveform branch of HybridEEGNetFusion.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    x_e = torch.tensor(eeg_batch, dtype=torch.float32, device=device)
    x_d = torch.tensor(dsp_batch, dtype=torch.float32, device=device)
    base_e = torch.zeros_like(x_e)
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=device)[1:]

    total_grad = torch.zeros_like(x_e)
    for alpha in alphas:
        inp_e = (base_e + alpha * (x_e - base_e)).detach().requires_grad_(True)
        logits = model(inp_e, x_d)
        score = logits[:, target_class].sum()
        grad = torch.autograd.grad(score, inp_e)[0]
        total_grad += grad.detach()

    ig = (x_e - base_e) * (total_grad / steps)
    ch_attr = ig.abs().mean(dim=(0, 1, 3)).cpu().numpy()
    return ch_attr / (np.max(ch_attr) + 1e-12)
