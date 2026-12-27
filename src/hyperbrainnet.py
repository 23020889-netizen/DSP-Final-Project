"""
HyperBrainNet: Dual-Scale Neurophysiological Deep Learning Architecture (PyTorch GPU)
for Leakage-Free EEG Dementia Classification (AD vs FTD vs CN) on OpenNeuro ds004504.

Combines TWO orthogonal, strictly leakage-free Deep Learning pillars via parameter-free
symmetric 50/50 probability fusion:
  - Pillar I  (Mesoscale Multi-Crop Topological BrainNetCNN — `BrainNetRDCModel`):
              Learnable 28-ch Connectome Channel Attention -> Edge-to-Edge (E2E) ->
              Edge-to-Node (E2N) -> Anatomical 5-Lobe Node-to-Graph (N2G) fused with
              static & dynamic metastability encoders + 10x Multi-Crop Test-Time Augmentation.
  - Pillar II (Macroscale Dual-Axis MS-RDCNet-CSD — `FastMSRDCNetAxis`):
              * Axis 1 (Dementia vs CN): 6-Branch Multi-Ref Riemannian SPD (A1-A2 + Surface
                Laplacian CSD) + CAR Microstates + Static FC with Exact Uniform-3-Class Bayes 2:1 Prior.
              * Axis 2 (AD vs FTD): 5-Branch dFC Brain-Graph & Slow-Edge Metastability +
                Multi-Scale Complexity MAD + Slow SPD/FC with Balanced 1:1 Prior.
              * Exact Law of Total Probability Chain Rule:
                P(AD) = P(Dem)*P(AD|Dem), P(FTD) = P(Dem)*(1 - P(AD|Dem)), P(CN) = 1 - P(Dem).

Includes:
  - Complete epoch-by-epoch, fold-by-fold training log collection (train_loss, val_loss,
    val_acc, val_auc, lr, epoch_time_s) with ZERO validation leakage into training!
  - Model checkpoint saving per fold (`models/hyperbrainnet_*.pt`): every ensemble seed is kept, so
    `src/inference.py` reproduces the reported out-of-fold probabilities from the files alone.
  - Native XAI extraction: 19-electrode Input×Gradient Topomap saliency, 28-ch connectome
    channel attention, and Pillar II multi-branch attention weights.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

from src.multiscale_features import STD_CHANNELS, CH_IDX, LOBE_LIST, LOBES

LOBE_INDICES = [LOBES[name] for name in LOBE_LIST]
_P_LOBE_NP = np.zeros((5, 19), dtype=np.float32)
for _li, _idxs in enumerate(LOBE_INDICES):
    _P_LOBE_NP[_li, _idxs] = 1.0 / len(_idxs)


# ═══════════════════════════════════════════════════════════════════════════
# PILLAR I: MESOSCALE TOPOLOGICAL MULTI-CROP BRAINNETCNN
# ═══════════════════════════════════════════════════════════════════════════
class E2EBlock(nn.Module):
    """BrainNetCNN Edge-to-Edge Cross-Filter (Kawahara et al., NeuroImage 2017)."""
    def __init__(self, in_ch, out_ch, n_nodes=19):
        super().__init__()
        self.cr = nn.Conv2d(in_ch, out_ch, kernel_size=(1, n_nodes), bias=False)
        self.cc = nn.Conv2d(in_ch, out_ch, kernel_size=(n_nodes, 1), bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.gelu(self.bn(self.cr(x) + self.cc(x)))


class BrainNetRDCModel(nn.Module):
    """
    Topological BrainNetCNN (E2E -> E2N -> Anatomical 5-Lobe N2G) +
    Static & Dynamic Metastability Encoders + Cross-Modal Gated Fusion.
    """
    def __init__(self, in_ch=28, d_stat=427, d_dyn=1267, n_out=3, dropout=0.45):
        super().__init__()
        self.register_buffer("P_lobe", torch.tensor(_P_LOBE_NP, dtype=torch.float32))
        self.ch_logits = nn.Parameter(torch.zeros(in_ch))
        self.e2e = E2EBlock(in_ch, 24, n_nodes=19)
        self.drop2d = nn.Dropout2d(dropout * 0.6)
        self.e2n = nn.Conv2d(24, 32, kernel_size=(1, 19), bias=False)
        self.bn_n = nn.BatchNorm1d(32)
        self.n2g = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(7 * 32, 48), nn.LayerNorm(48), nn.GELU()
        )
        self.enc_stat = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_stat, 32), nn.LayerNorm(32), nn.GELU()
        )
        self.enc_dyn = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_dyn, 32), nn.LayerNorm(32), nn.GELU()
        )
        self.fusion_gate = nn.Sequential(nn.Linear(112, 112), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(112, 32), nn.LayerNorm(32), nn.GELU(),
            nn.Dropout(dropout * 0.6), nn.Linear(32, n_out),
        )

    def forward(self, M, vs, vd):
        cw = F.softmax(self.ch_logits, dim=0) * float(M.size(1))
        H_e = self.drop2d(self.e2e(M * cw.view(1, -1, 1, 1)))
        H_n = F.gelu(self.bn_n(self.e2n(H_e).squeeze(-1))).transpose(1, 2)  # (B, 19, 32)
        H_l = torch.einsum("lc,bcd->bld", self.P_lobe, H_n)                 # (B, 5, 32)
        h_g = self.n2g(torch.cat([H_l, H_n.mean(1, keepdim=True), H_n.std(1, keepdim=True)], dim=1).flatten(1))
        z = torch.cat([h_g, self.enc_stat(vs), self.enc_dyn(vd)], dim=1)
        return self.head(z * self.fusion_gate(z))

    def get_channel_attention(self):
        with torch.no_grad():
            return F.softmax(self.ch_logits, dim=0).cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════
# PILLAR II: MACROSCALE DUAL-AXIS MS-RDCNET-CSD
# ═══════════════════════════════════════════════════════════════════════════
class FastMSRDCNetAxis(nn.Module):
    """
    Fused Single-GEMM Block-Masked Multi-Branch Attention Network with residual linear+nonlinear
    branch logits, BranchDropout regularization, and cross-branch interaction head.
    """
    def __init__(self, branch_dims, emb_dim=16, dropout=0.45):
        super().__init__()
        self.n_b = len(branch_dims)
        self.emb_dim = emb_dim
        self.d_tot = sum(branch_dims)
        self.W_enc = nn.Linear(self.d_tot, self.n_b * emb_dim)
        self.W_lin = nn.Linear(self.d_tot, self.n_b)

        me = torch.zeros(self.n_b * emb_dim, self.d_tot)
        ml = torch.zeros(self.n_b, self.d_tot)
        off = 0
        for b, d in enumerate(branch_dims):
            me[b * emb_dim : (b + 1) * emb_dim, off : off + d] = 1.0
            ml[b, off : off + d] = 1.0
            off += d
        self.register_buffer("mask_enc", me)
        self.register_buffer("mask_lin", ml)

        self.in_drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(emb_dim)
        self.gate_fc = nn.Linear(emb_dim, emb_dim)
        self.nl_head = nn.Linear(emb_dim, 1)
        self.prior_w = nn.Parameter(torch.zeros(self.n_b))
        self.attn_q = nn.Linear(emb_dim, 1)
        self.cross_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.n_b * emb_dim, emb_dim),
            nn.LayerNorm(emb_dim), nn.GELU(), nn.Dropout(dropout * 0.7), nn.Linear(emb_dim, 1),
        )
        self.alpha_cross = nn.Parameter(torch.tensor(-0.5))

    def effective_num_params(self):
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        masked_zeros = int((self.mask_enc == 0).sum().item() + (self.mask_lin == 0).sum().item())
        return total - masked_zeros

    def forward(self, x, b_drop=0.0, return_attn=False):
        xd = self.in_drop(x)
        H = F.linear(xd, self.W_enc.weight * self.mask_enc, self.W_enc.bias).view(x.size(0), self.n_b, self.emb_dim)
        H = F.gelu(self.ln(H))
        H = H * torch.sigmoid(self.gate_fc(H))
        L = 0.5 * F.linear(xd, self.W_lin.weight * self.mask_lin, self.W_lin.bias) + 0.5 * self.nl_head(H).squeeze(-1)
        a = self.attn_q(H).squeeze(-1) + self.prior_w.unsqueeze(0)
        if self.training and b_drop > 0:
            dm = torch.rand_like(a) < b_drop
            dm = dm & (~dm.all(dim=-1, keepdim=True))
            a = a.masked_fill(dm, -1e4)
        w = F.softmax(a, dim=-1)
        g = torch.sigmoid(self.alpha_cross)
        out = (1.0 - g) * torch.sum(L * w, dim=-1) + g * self.cross_head((H * w.unsqueeze(-1)).flatten(1)).squeeze(-1)
        if return_attn:
            return out, w
        return out


def pack_axis_state(model):
    """
    Compact CPU copy of a FastMSRDCNetAxis state: the block masks follow from `dims`, and masked-out
    weights never reach the output, so only the active weights are kept (~0.5 MB instead of ~6 MB).
    """
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("mask_")}
    state["W_enc.weight"] = state["W_enc.weight"][model.mask_enc.cpu().bool()]
    state["W_lin.weight"] = state["W_lin.weight"][model.mask_lin.cpu().bool()]
    return state


def unpack_axis_state(state, dims):
    """Rebuild an eval-mode FastMSRDCNetAxis from `pack_axis_state` output or from a plain state_dict."""
    model = FastMSRDCNetAxis(dims)
    state = dict(state)
    for name, mask in (("W_enc.weight", model.mask_enc), ("W_lin.weight", model.mask_lin)):
        if state[name].dim() == 1:
            full = torch.zeros_like(mask)
            full[mask.bool()] = state[name]
            state[name] = full
    state.setdefault("mask_enc", model.mask_enc)
    state.setdefault("mask_lin", model.mask_lin)
    model.load_state_dict(state)
    return model.eval()


def count_hyperbrainnet_params(feat_dict):
    """Exact effective trainable parameter breakdown across Pillar I & Pillar II."""
    m_p1 = BrainNetRDCModel(28, feat_dict["v_stat"].shape[1], feat_dict["v_dyn"].shape[1], n_out=3)
    p1_n = sum(p.numel() for p in m_p1.parameters() if p.requires_grad)
    dem_dims = [V.shape[1] for _, V in feat_dict["dem_branches"]]
    af_dims = [V.shape[1] for _, V in feat_dict["af_branches"]]
    p2_dem_n = FastMSRDCNetAxis(dem_dims).effective_num_params()
    p2_af_n = FastMSRDCNetAxis(af_dims).effective_num_params()
    return {
        "pillar1_brainnetcnn": int(p1_n),
        "pillar2_msrdcnet_dem": int(p2_dem_n),
        "pillar2_msrdcnet_af": int(p2_af_n),
        "pillar2_total": int(p2_dem_n + p2_af_n),
        "total_effective": int(p1_n + p2_dem_n + p2_af_n),
    }


def _fast_binary_auc_epochs(y_bin, scores_2d):
    """Exact Mann-Whitney U ROC-AUC vectorized across all E epochs: scores_2d shape (E, N)."""
    y_bin = np.asarray(y_bin, dtype=np.float64)
    n1 = float(y_bin.sum())
    n0 = float(len(y_bin) - n1)
    if n1 == 0 or n0 == 0:
        return np.full(scores_2d.shape[0], np.nan, dtype=np.float64)
    rk = rankdata(scores_2d, axis=1)
    return ((rk * y_bin[None, :]).sum(axis=1) - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)


def _fast_ovr_macro_auc_epochs(y_int, probs_3d):
    """Exact OvR Macro ROC-AUC vectorized across all E epochs: probs_3d shape (E, N, 3)."""
    if len(np.unique(y_int)) < 3:
        return np.full(probs_3d.shape[0], np.nan, dtype=np.float64)
    aucs = [_fast_binary_auc_epochs((y_int == c).astype(np.float64), probs_3d[:, :, c]) for c in range(3)]
    return np.mean(aucs, axis=0)


def _agg_tta_probs_epochs(raw_3d, te_subjs, te_si, te_full, is_binary=False):
    """Vectorized 50/50 full+crop TTA aggregation across all E epochs simultaneously."""
    E = raw_3d.shape[0]
    S = len(te_subjs)
    out = np.empty((E, S) if is_binary else (E, S, raw_3d.shape[-1]), dtype=np.float32)
    for idx_s, s in enumerate(te_subjs):
        ms = te_si == s
        v = 0.5 * raw_3d[:, ms & (te_full == 1)].mean(axis=1) + 0.5 * raw_3d[:, ms & (te_full == 0)].mean(axis=1)
        out[:, idx_s] = (1.0 / (1.0 + np.exp(-v))) if is_binary else v
    return out


def _agg_tta_probs(raw_arr, te_subjs, te_si, te_full, is_binary=False):
    out_s = []
    for s in te_subjs:
        ms = te_si == s
        v = 0.5 * raw_arr[ms & (te_full == 1)].mean(axis=0) + 0.5 * raw_arr[ms & (te_full == 0)].mean(axis=0)
        out_s.append(float(1.0 / (1.0 + np.exp(-v))) if is_binary else v)
    return np.array(out_s, dtype=np.float32)


def _compute_electrode_saliency(model, M_full_t, vs_full_t, vd_full_t, target_class=None):
    """
    Gradient x Input saliency on the 19x19 connectivity tensor M_conn ->
    aggregated symmetrically over incident edges (row+col) per electrode (19,) for Topomap XAI.
    """
    model.eval()
    M_in = M_full_t.detach().clone().requires_grad_(True)
    out = model(M_in, vs_full_t.detach(), vd_full_t.detach())
    if target_class is None:
        score = out.squeeze(-1).sum()
    else:
        score = out[:, target_class].sum()
    model.zero_grad(set_to_none=True)
    score.backward()
    grad_x_in = (M_in.grad * M_in).abs().detach().cpu().numpy()  # (N_s, 28, 19, 19)
    # Sum over channels and both row/col endpoints -> (19,) electrode importance
    node_imp = grad_x_in.mean(axis=(0, 1))
    imp19 = 0.5 * (node_imp.sum(axis=1) + node_imp.sum(axis=0))
    return (imp19 / (imp19.max() + 1e-12)).astype(np.float32)


def train_pillar1_fold(
    feat_dict, tr_subjs, te_subjs, n_out=3, y_crop_override=None,
    n_seeds=3, epochs=45, seed_base=42, device=None, collect_logs=True,
    fold_idx=0, task_name="3class",
):
    """
    Train Pillar I (Multi-Crop Topological BrainNetCNN) on one subject-independent fold.
    Returns (oof_subj_probs, fold_logs, xai_dict, checkpoint_dict with the last-epoch weights of all seeds).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    M_all, Vs_all, Vd_all = feat_dict["M_conn"], feat_dict["v_stat"], feat_dict["v_dyn"]
    crop_si, crop_full, crop_y = feat_dict["crop_sidx"], feat_dict["crop_is_full"], feat_dict["crop_y"]
    subj_y = feat_dict["subj_y"]

    tr_m = np.isin(crop_si, tr_subjs)
    te_m = np.isin(crop_si, te_subjs)

    # Strictly fold-internal standardization (0% leakage)
    mu_m, sd_m = M_all[tr_m].mean(0, keepdims=True), M_all[tr_m].std(0, keepdims=True) + 1e-6
    M_tr_t = torch.tensor(np.clip((M_all[tr_m] - mu_m) / sd_m, -5, 5), dtype=torch.float32, device=device)
    M_te_t = torch.tensor(np.clip((M_all[te_m] - mu_m) / sd_m, -5, 5), dtype=torch.float32, device=device)

    mu_s, sd_s = Vs_all[tr_m].mean(0, keepdims=True), Vs_all[tr_m].std(0, keepdims=True) + 1e-6
    Vs_tr_t = torch.tensor(np.clip((Vs_all[tr_m] - mu_s) / sd_s, -5, 5) / np.sqrt(Vs_all.shape[1]), dtype=torch.float32, device=device)
    Vs_te_t = torch.tensor(np.clip((Vs_all[te_m] - mu_s) / sd_s, -5, 5) / np.sqrt(Vs_all.shape[1]), dtype=torch.float32, device=device)

    mu_d, sd_d = Vd_all[tr_m].mean(0, keepdims=True), Vd_all[tr_m].std(0, keepdims=True) + 1e-6
    Vd_tr_t = torch.tensor(np.clip((Vd_all[tr_m] - mu_d) / sd_d, -5, 5) / np.sqrt(Vd_all.shape[1]), dtype=torch.float32, device=device)
    Vd_te_t = torch.tensor(np.clip((Vd_all[te_m] - mu_d) / sd_d, -5, 5) / np.sqrt(Vd_all.shape[1]), dtype=torch.float32, device=device)

    ytr = crop_y[tr_m] if y_crop_override is None else y_crop_override[tr_m]
    yte = crop_y[te_m] if y_crop_override is None else y_crop_override[te_m]
    y_t = torch.tensor(ytr, dtype=torch.long if n_out == 3 else torch.float32, device=device)
    yte_t = torch.tensor(yte, dtype=torch.long if n_out == 3 else torch.float32, device=device)
    y_te_subj = subj_y[te_subjs] if n_out == 3 else (subj_y[te_subjs] == 0).astype(int)

    if n_out == 3:
        cnt = np.bincount(ytr, minlength=3).astype(np.float32)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (3.0 * np.maximum(cnt, 1.0)), device=device), label_smoothing=0.05)
        crit_val = nn.CrossEntropyLoss()
    else:
        pw = torch.tensor([max(float((1 - y_t).sum()), 1.0) / max(float(y_t.sum()), 1.0)], device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        crit_val = nn.BCEWithLogitsLoss()

    te_si, te_full = crop_si[te_m], crop_full[te_m]
    Ntr = len(ytr)
    preds, ch_attns, sal_ad_l, sal_ftd_l = [], [], [], []
    seed_logs = []
    saved_states = []

    for sd in range(n_seeds):
        torch.manual_seed(seed_base + sd * 17)
        np.random.seed(seed_base + sd * 17)
        m = BrainNetRDCModel(28, Vs_all.shape[1], Vd_all.shape[1], n_out=n_out).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=8e-2, fused=(device.type == "cuda"))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        if collect_logs:
            tr_loss_hist = torch.empty(epochs, device=device)
            val_loss_hist = torch.empty(epochs, device=device)
            val_out_hist = torch.empty((epochs, M_te_t.size(0), n_out) if n_out == 3 else (epochs, M_te_t.size(0)), device=device)
            lr_hist = [0.0] * epochs
            t_hist = [0.0] * epochs

        for ep in range(epochs):
            t_ep = time.time()
            m.train()
            perm = torch.randperm(Ntr, device=device)
            tr_loss_t = torch.zeros((), device=device)
            n_b = 0
            for st in range(0, Ntr, 64):
                bi = perm[st : st + 64]
                mb = M_tr_t[bi] + torch.randn_like(M_tr_t[bi]) * 0.10
                vsb = Vs_tr_t[bi] + torch.randn_like(Vs_tr_t[bi]) * 0.003
                vdb = Vd_tr_t[bi] + torch.randn_like(Vd_tr_t[bi]) * 0.003
                yb = y_t[bi]
                if np.random.rand() < 0.5:
                    lam = float(np.random.beta(0.4, 0.4))
                    rp = torch.randperm(len(bi), device=device)
                    out = m(lam * mb + (1 - lam) * mb[rp], lam * vsb + (1 - lam) * vsb[rp], lam * vdb + (1 - lam) * vdb[rp])
                    loss = (lam * crit(out, yb) + (1 - lam) * crit(out, yb[rp])) if n_out == 3 else crit(out.squeeze(-1), lam * yb + (1 - lam) * yb[rp])
                else:
                    out = m(mb, vsb, vdb)
                    loss = crit(out, yb) if n_out == 3 else crit(out.squeeze(-1), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
                if collect_logs:
                    tr_loss_t = tr_loss_t + loss.detach()
                n_b += 1

            lr_cur = float(opt.param_groups[0]["lr"])
            sched.step()

            if collect_logs:
                tr_loss_hist[ep] = tr_loss_t / max(n_b, 1)
                m.eval()
                with torch.no_grad():
                    o_val = m(M_te_t, Vs_te_t, Vd_te_t)
                    val_loss_hist[ep] = crit_val(o_val, yte_t) if n_out == 3 else crit_val(o_val.squeeze(-1), yte_t)
                    val_out_hist[ep] = F.softmax(o_val, dim=-1) if n_out == 3 else o_val.squeeze(-1)
                lr_hist[ep] = lr_cur
                t_hist[ep] = time.time() - t_ep

        ep_hist = []
        if collect_logs:
            tr_losses_np = tr_loss_hist.cpu().numpy()
            val_losses_np = val_loss_hist.cpu().numpy()
            val_outs_np = val_out_hist.cpu().numpy()
            sp_all = _agg_tta_probs_epochs(val_outs_np, te_subjs, te_si, te_full, is_binary=(n_out == 1))
            if n_out == 3:
                v_accs = (np.argmax(sp_all, axis=2) == y_te_subj[None, :]).mean(axis=1)
                v_aucs = _fast_ovr_macro_auc_epochs(y_te_subj, sp_all)
            else:
                v_accs = ((sp_all >= 0.5).astype(int) == y_te_subj[None, :]).mean(axis=1)
                v_aucs = _fast_binary_auc_epochs(y_te_subj, sp_all)
            for ep in range(epochs):
                va = float(v_aucs[ep])
                ep_hist.append({
                    "task": task_name, "pillar": "Pillar1_BrainNetCNN",
                    "fold": fold_idx + 1, "seed": sd + 1, "epoch": ep + 1,
                    "train_loss": round(float(tr_losses_np[ep]), 5),
                    "val_loss": round(float(val_losses_np[ep]), 5),
                    "val_acc": round(float(v_accs[ep]) * 100.0, 2),
                    "val_auc": round(va, 4) if not np.isnan(va) else None,
                    "lr": round(lr_hist[ep], 6),
                    "epoch_time_s": round(t_hist[ep], 4),
                })

        m.eval()
        with torch.no_grad():
            o = m(M_te_t, Vs_te_t, Vd_te_t)
            preds.append(F.softmax(o, dim=-1).cpu().numpy() if n_out == 3 else o.squeeze(-1).cpu().numpy())
        ch_attns.append(m.get_channel_attention())
        if n_out == 3 and sd == 0:
            full_idx = np.where(te_full == 1)[0]
            sal_ad_l.append(_compute_electrode_saliency(m, M_te_t[full_idx], Vs_te_t[full_idx], Vd_te_t[full_idx], target_class=0))
            sal_ftd_l.append(_compute_electrode_saliency(m, M_te_t[full_idx], Vs_te_t[full_idx], Vd_te_t[full_idx], target_class=1))
        saved_states.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        seed_logs.extend(ep_hist)

    raw_avg = np.mean(preds, axis=0)
    out_probs = _agg_tta_probs(raw_avg, te_subjs, te_si, te_full, is_binary=(n_out == 1))
    xai = {
        "ch_attn": np.mean(ch_attns, axis=0).astype(np.float32),
        "electrode_sal_ad": np.mean(sal_ad_l, axis=0).astype(np.float32) if sal_ad_l else None,
        "electrode_sal_ftd": np.mean(sal_ftd_l, axis=0).astype(np.float32) if sal_ftd_l else None,
    }
    # Tensors only, so that torch.load works with its default weights_only=True
    ckpt = {"state_dicts": saved_states}
    for name, arr in (("mu_m", mu_m), ("sd_m", sd_m), ("mu_s", mu_s), ("sd_s", sd_s), ("mu_d", mu_d), ("sd_d", sd_d)):
        ckpt[name] = torch.from_numpy(np.array(arr, dtype=np.float32))
    return out_probs, seed_logs, xai, ckpt


def train_pillar2_axis_fold(
    branches, idx_tr, y_tr_bin, idx_te, y_te_bin=None,
    mode="bayes_2to1", n_seeds=5, epochs=110, lr=4e-3, wd=0.8, seed_base=42,
    device=None, collect_logs=True, fold_idx=0, task_name="3class", axis_name="Axis1_Dem",
    val_subset_mask=None,
):
    """
    Train one Dual-Axis MS-RDCNet-CSD binary axis on one subject-independent fold.
    Returns (oof_probs_te, fold_logs, mean_branch_attn, ckpt_dict).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    tr_l, te_l, dims, scalers = [], [], [], []
    for _, V in branches:
        Vc = np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)
        sc = StandardScaler()
        tr_l.append((np.clip(sc.fit_transform(Vc[idx_tr]), -5, 5) / np.sqrt(V.shape[1])).astype(np.float32))
        te_l.append((np.clip(sc.transform(Vc[idx_te]), -5, 5) / np.sqrt(V.shape[1])).astype(np.float32))
        dims.append(V.shape[1])
        scalers.append((sc.mean_.astype(np.float32), sc.scale_.astype(np.float32)))

    Xtr = torch.tensor(np.hstack(tr_l), dtype=torch.float32, device=device)
    Xte = torch.tensor(np.hstack(te_l), dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr_bin, dtype=torch.float32, device=device)
    do_log = bool(collect_logs and y_te_bin is not None and len(y_te_bin) > 0)
    if do_log:
        Xval = Xte[torch.as_tensor(val_subset_mask, dtype=torch.bool, device=device)] if val_subset_mask is not None else Xte
        yte_t = torch.tensor(y_te_bin, dtype=torch.float32, device=device)
    else:
        Xval, yte_t = None, None

    if mode == "bayes_2to1":
        pw = torch.tensor([(2.0 * max(float((1 - y_t).sum()), 1.0)) / max(float(y_t.sum()), 1.0)], device=device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    elif mode == "pos_weight":
        pw = torch.tensor([max(float((1 - y_t).sum()), 1.0) / max(float(y_t.sum()), 1.0)], device=device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        bce = nn.BCEWithLogitsLoss()
    bce_val = nn.BCEWithLogitsLoss()

    l_ens, w_ens, seed_logs = [], [], []
    saved_states = []

    for sd in range(n_seeds):
        torch.manual_seed(seed_base + sd * 19)
        np.random.seed(seed_base + sd * 19)
        m = FastMSRDCNetAxis(dims, emb_dim=16, dropout=0.45).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd, fused=(device.type == "cuda"))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        if do_log:
            tr_loss_hist = torch.empty(epochs, device=device)
            val_loss_hist = torch.empty(epochs, device=device)
            val_logit_hist = torch.empty((epochs, Xval.size(0)), device=device)
            lr_hist = [0.0] * epochs
            t_hist = [0.0] * epochs

        for ep in range(epochs):
            t_ep = time.time()
            m.train()
            xb = Xtr + torch.randn_like(Xtr) * 0.0025
            yb = y_t
            if (ep % 2) == 0:
                lam = float(np.random.beta(0.4, 0.4))
                rp = torch.randperm(len(yb), device=device)
                loss = bce(m(lam * xb + (1 - lam) * xb[rp], b_drop=0.15), lam * yb + (1 - lam) * yb[rp])
            else:
                loss = bce(m(xb, b_drop=0.15), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            lr_cur = float(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()

            if do_log:
                tr_loss_hist[ep] = loss.detach()
                m.eval()
                with torch.no_grad():
                    lv = m(Xval, b_drop=0.0)
                    val_loss_hist[ep] = bce_val(lv, yte_t)
                    val_logit_hist[ep] = lv
                lr_hist[ep] = lr_cur
                t_hist[ep] = time.time() - t_ep

        ep_hist = []
        if do_log:
            tr_losses_np = tr_loss_hist.cpu().numpy()
            val_losses_np = val_loss_hist.cpu().numpy()
            val_probs_np = 1.0 / (1.0 + np.exp(-val_logit_hist.cpu().numpy()))
            y_te_arr = np.asarray(y_te_bin, dtype=int)
            v_accs = ((val_probs_np >= 0.5).astype(int) == y_te_arr[None, :]).mean(axis=1)
            v_aucs = _fast_binary_auc_epochs(y_te_arr, val_probs_np)
            for ep in range(epochs):
                va = float(v_aucs[ep])
                ep_hist.append({
                    "task": task_name, "pillar": f"Pillar2_MSRDCNet_{axis_name}",
                    "fold": fold_idx + 1, "seed": sd + 1, "epoch": ep + 1,
                    "train_loss": round(float(tr_losses_np[ep]), 5),
                    "val_loss": round(float(val_losses_np[ep]), 5),
                    "val_acc": round(float(v_accs[ep]) * 100.0, 2),
                    "val_auc": round(va, 4) if not np.isnan(va) else None,
                    "lr": round(lr_hist[ep], 6),
                    "epoch_time_s": round(t_hist[ep], 4),
                })

        m.eval()
        with torch.no_grad():
            lte, wte = m(Xte, b_drop=0.0, return_attn=True)
            l_ens.append(lte.cpu().numpy())
            w_ens.append(wte.mean(0).cpu().numpy())
        saved_states.append(pack_axis_state(m))
        seed_logs.extend(ep_hist)

    probs = 1.0 / (1.0 + np.exp(-np.mean(l_ens, axis=0)))
    ckpt = {
        "state_dicts": saved_states, "dims": dims,
        "scalers": [(torch.from_numpy(mu), torch.from_numpy(sd)) for mu, sd in scalers],
    }
    return probs.astype(np.float32), seed_logs, np.mean(w_ens, axis=0).astype(np.float32), ckpt


def chain_exact_3class(p_dem, p_af):
    """Exact Law of Total Probability under Uniform-3-Class Prior (Stage 1 = 2:1, Stage 2 = 1:1)."""
    return np.column_stack([p_dem * p_af, p_dem * (1.0 - p_af), 1.0 - p_dem]).astype(np.float32)


def run_hyperbrainnet_3class_cv(
    feat_dict, subj_folds, n_seeds_p1=3, n_seeds_p2=5, p1_epochs=45, p2_epochs=110,
    models_dir=None, device=None, collect_logs=True, verbose=True,
):
    """
    Full Subject-Independent CV for HyperBrainNet (50/50 MultiCrop BrainNetCNN + Dual-Axis MS-RDCNet-CSD).
    Returns dict with OOF probabilities (p1, p2, fused), complete epoch-level training logs, and XAI arrays.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    subj_y = feat_dict["subj_y"]
    n_subj = len(subj_y)
    oo_p1 = np.zeros((n_subj, 3), dtype=np.float32)
    oo_p2 = np.zeros((n_subj, 3), dtype=np.float32)
    oo_dem2 = np.zeros(n_subj, dtype=np.float32)
    oo_af2 = np.zeros(n_subj, dtype=np.float32)

    all_logs = []
    ch_attns, sal_ad_l, sal_ftd_l, w_dem_l, w_af_l = [], [], [], [], []
    fold_summaries = []

    for fi, (tr, te) in enumerate(subj_folds):
        tf = time.time()
        ytr, yte = subj_y[tr], subj_y[te]
        dm_tr = ytr != 2
        dm_te = yte != 2

        # Pillar I: Multi-Crop Topological BrainNetCNN
        p1_te, log_p1, xai_p1, ckpt_p1 = train_pillar1_fold(
            feat_dict, tr, te, n_out=3, n_seeds=n_seeds_p1, epochs=p1_epochs,
            seed_base=42 + fi * 100, device=device, collect_logs=collect_logs,
            fold_idx=fi, task_name="3class",
        )
        oo_p1[te] = p1_te
        ch_attns.append(xai_p1["ch_attn"])
        if xai_p1["electrode_sal_ad"] is not None:
            sal_ad_l.append(xai_p1["electrode_sal_ad"])
            sal_ftd_l.append(xai_p1["electrode_sal_ftd"])

        # Pillar II: Dual-Axis MS-RDCNet-CSD (Axis 1: Exact Bayes 2:1 Dem vs CN; Axis 2: Balanced 1:1 AD vs FTD)
        pd_te, log_d2, w_d, ckpt_d2 = train_pillar2_axis_fold(
            feat_dict["dem_branches"], tr, (ytr != 2).astype(np.float32),
            te, (yte != 2).astype(np.float32),
            mode="bayes_2to1", n_seeds=n_seeds_p2, epochs=p2_epochs,
            seed_base=42 + fi * 100, device=device, collect_logs=collect_logs,
            fold_idx=fi, task_name="3class", axis_name="Axis1_Dem",
        )
        # Evaluate Axis 2 validation monitoring only on Dementia test subjects (single pass, zero extra training)
        te_dm_y = (yte[dm_te] == 0).astype(np.float32) if (collect_logs and dm_te.sum() >= 2) else None
        pa_te_all, log_a2, w_a, ckpt_a2 = train_pillar2_axis_fold(
            feat_dict["af_branches"], tr[dm_tr], (ytr[dm_tr] == 0).astype(np.float32),
            te, te_dm_y, mode="pos_weight", n_seeds=n_seeds_p2, epochs=p2_epochs,
            seed_base=542 + fi * 100, device=device, collect_logs=(te_dm_y is not None),
            fold_idx=fi, task_name="3class", axis_name="Axis2_AF",
            val_subset_mask=dm_te if te_dm_y is not None else None,
        )

        oo_dem2[te] = pd_te
        oo_af2[te] = pa_te_all
        oo_p2[te] = chain_exact_3class(pd_te, pa_te_all)
        w_dem_l.append(w_d)
        w_af_l.append(w_a)
        all_logs.extend(log_p1)
        all_logs.extend(log_d2)
        all_logs.extend(log_a2)

        if models_dir is not None:
            torch.save(
                {"pillar1": ckpt_p1, "pillar2_dem": ckpt_d2, "pillar2_af": ckpt_a2},
                os.path.join(models_dir, f"hyperbrainnet_3class_fold{fi}.pt"),
            )

        pf_te = 0.5 * oo_p1[te] + 0.5 * oo_p2[te]
        f_acc = accuracy_score(yte, np.argmax(pf_te, axis=1)) * 100.0
        f_auc = roc_auc_score(yte, pf_te, multi_class="ovr", average="macro")
        fold_summaries.append({"fold": fi + 1, "acc": round(f_acc, 2), "auc": round(f_auc, 4), "time_s": round(time.time() - tf, 2)})
        if verbose:
            print(f"  [HyperBrainNet 3-Class Fold {fi+1}/{len(subj_folds)}] ({time.time()-tf:.1f}s) | "
                  f"P1 Acc={accuracy_score(yte, np.argmax(p1_te,1))*100:.1f}% | "
                  f"P2 AUC={roc_auc_score(yte, oo_p2[te], multi_class='ovr', average='macro'):.4f} | "
                  f"Fused Acc={f_acc:.2f}%, Macro-AUC={f_auc:.4f}")

    oo_fused = 0.5 * oo_p1 + 0.5 * oo_p2
    return {
        "oof_p1": oo_p1, "oof_p2": oo_p2, "oof_fused": oo_fused,
        "oof_p2_dem": oo_dem2, "oof_p2_af": oo_af2,
        "logs": all_logs, "fold_summaries": fold_summaries,
        "xai": {
            "ch_attn_28": np.mean(ch_attns, axis=0).astype(np.float32),
            "electrode_sal_ad": np.mean(sal_ad_l, axis=0).astype(np.float32) if sal_ad_l else np.zeros(19, dtype=np.float32),
            "electrode_sal_ftd": np.mean(sal_ftd_l, axis=0).astype(np.float32) if sal_ftd_l else np.zeros(19, dtype=np.float32),
            "p2_dem_branch_attn": np.mean(w_dem_l, axis=0).astype(np.float32),
            "p2_af_branch_attn": np.mean(w_af_l, axis=0).astype(np.float32),
            "p2_dem_branch_names": [b[0] for b in feat_dict["dem_branches"]],
            "p2_af_branch_names": [b[0] for b in feat_dict["af_branches"]],
        },
    }


def run_hyperbrainnet_binary_ad_cn_cv(
    feat_dict, subj_folds_ac, n_seeds_p1=3, n_seeds_p2=5, p1_epochs=45, p2_epochs=110,
    models_dir=None, device=None, collect_logs=True, verbose=True,
):
    """
    Full Subject-Independent CV for HyperBrainNet on Binary AD vs CN (65 subjects).
    Returns dict with OOF probabilities (p1, p2, fused) and epoch-level training logs.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    subj_y = feat_dict["subj_y"]
    n_subj = len(subj_y)
    crop_y_ac = (feat_dict["crop_y"] == 0).astype(np.float32)

    oo_p1 = np.zeros(n_subj, dtype=np.float32)
    oo_p2 = np.zeros(n_subj, dtype=np.float32)
    ac_mask = np.zeros(n_subj, dtype=bool)
    all_logs = []

    for fi, (tr, te) in enumerate(subj_folds_ac):
        tf = time.time()
        ytr_b = (subj_y[tr] == 0).astype(np.float32)
        yte_b = (subj_y[te] == 0).astype(np.float32)

        p1_te, log_p1, _, ckpt_p1 = train_pillar1_fold(
            feat_dict, tr, te, n_out=1, y_crop_override=crop_y_ac,
            n_seeds=n_seeds_p1, epochs=p1_epochs, seed_base=900 + fi * 100,
            device=device, collect_logs=collect_logs, fold_idx=fi, task_name="ad_vs_cn",
        )
        p2_te, log_p2, _, ckpt_p2 = train_pillar2_axis_fold(
            feat_dict["dem_branches"], tr, ytr_b, te, yte_b,
            mode="pos_weight", n_seeds=n_seeds_p2, epochs=p2_epochs,
            seed_base=900 + fi * 100, device=device, collect_logs=collect_logs,
            fold_idx=fi, task_name="ad_vs_cn", axis_name="AD_vs_CN",
        )
        oo_p1[te] = p1_te
        oo_p2[te] = p2_te
        ac_mask[te] = True
        all_logs.extend(log_p1)
        all_logs.extend(log_p2)

        if models_dir is not None:
            torch.save(
                {"pillar1": ckpt_p1, "pillar2": ckpt_p2},
                os.path.join(models_dir, f"hyperbrainnet_ad_cn_fold{fi}.pt"),
            )

        pf_te = 0.5 * p1_te + 0.5 * p2_te
        if verbose:
            print(f"  [HyperBrainNet AD vs CN Fold {fi+1}/{len(subj_folds_ac)}] ({time.time()-tf:.1f}s) | "
                  f"P1 Acc={accuracy_score(yte_b, (p1_te>=0.5).astype(int))*100:.1f}% | "
                  f"P2 Acc={accuracy_score(yte_b, (p2_te>=0.5).astype(int))*100:.1f}% | "
                  f"Fused AUC={roc_auc_score(yte_b, pf_te):.4f}")

    oo_fused = 0.5 * oo_p1 + 0.5 * oo_p2
    return {
        "oof_p1": oo_p1, "oof_p2": oo_p2, "oof_fused": oo_fused,
        "ac_mask": ac_mask, "logs": all_logs,
    }
