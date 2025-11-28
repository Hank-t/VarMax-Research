import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm.auto import tqdm
import os

from prepData import RadioMLDataset, GroupedLabeledWrapper


# ---------- load soft targets from codebook ----------
def load_soft_targets(path, alpha=1.5):
    d = np.load(path, allow_pickle=True)
    codebook = d["codebook"].astype(np.float32)   # [C,K]
    class_names = d["class_names"]                # [C]

    soft = 0.5 * (1.0 + np.tanh(alpha * codebook))
    soft = soft.astype(np.float32)

    return soft, [str(c) for c in class_names], codebook


# ---------- dataset wrapper ----------
class ECOCDataset(Dataset):
    def __init__(self, base_dataset, soft_targets):
        self.base = base_dataset
        self.soft_targets = torch.from_numpy(soft_targets)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        t = self.soft_targets[int(y)]
        return x, t


# ---------- Shared RF Backbone ----------
class RFBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(9, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
        )

        self.res1 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64)
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
        )

        self.res2 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128)
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()

    def forward(self, x):
        # First conv block
        out = self.conv1(x)
        out = out + self.res1(out)

        # Second conv block
        out = self.conv2(out)
        out = out + self.res2(out)

        # Pool → Flatten → latent vector
        out = self.pool(out)      # [B, 128, 1]
        out = self.flatten(out)   # [B, 128]

        return out


# ---------- New ECOC Model Using Shared Backbone ----------
class ECOC40Model(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.K = K

        # Shared waveform encoder
        self.backbone = RFBackbone()

        # Linear layer produces all K bits at once
        self.bit_head = nn.Linear(128, K)

    def forward(self, x):
        h = self.backbone(x)        # [B, 128]
        out = self.bit_head(h)      # [B, K]
        return out


# ---------- F1 helper ----------
def binary_f1(pred, target):
    tp = ((pred == 1) & (target == 1)).sum().item()
    fp = ((pred == 1) & (target == 0)).sum().item()
    fn = ((pred == 0) & (target == 1)).sum().item()
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else (2 * tp) / denom


# =====================================================================
#                          UPDATED TRAINING LOOP
# =====================================================================
def train_ecoc_model(model, train_loader, val_loader,
                     epochs=25, base_lr=3e-4, device=None,
                     var_weights=None):

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)

    # -------- Optimizer + schedule --------
    opt = torch.optim.AdamW(model.parameters(),
                            lr=base_lr,
                            weight_decay=1e-4)

    total_steps = epochs * len(train_loader)
    warmup_steps = len(train_loader)  # 1 epoch warmup

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(1, total_steps - warmup_steps),
        eta_min=1e-6
    )

    crit = nn.BCEWithLogitsLoss(reduction='none')
    sigmoid = nn.Sigmoid()
    K = model.K

    # move weights to device
    var_weights = torch.tensor(var_weights, device=device)
    var_weights = var_weights / var_weights.mean()

    global_step = 0

    for ep in range(epochs):

        # -------- TRAIN --------
        model.train()
        total_loss = 0.0
        n_train = 0

        train_preds = [[] for _ in range(K)]
        train_trues = [[] for _ in range(K)]

        for x, t in tqdm(train_loader, desc=f"train ep {ep+1}", leave=False):
            x = x.to(device)
            t = t.to(device)

            # learning rate warmup
            if global_step < warmup_steps:
                lr_mult = float(global_step + 1) / warmup_steps
                for g in opt.param_groups:
                    g["lr"] = base_lr * lr_mult

            opt.zero_grad()

            out = model(x)  # [B,K]

            raw_loss = crit(out, t)  # [B,K]
            weighted_loss = raw_loss * var_weights  # [B,K]
            loss = weighted_loss.mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()

            if global_step >= warmup_steps:
                scheduler.step()

            global_step += 1

            total_loss += loss.item() * x.size(0)
            n_train += x.size(0)

            # F1
            with torch.no_grad():
                p = (sigmoid(out) >= 0.5).cpu()
                y = (t >= 0.5).cpu()
                for k in range(K):
                    train_preds[k].append(p[:, k])
                    train_trues[k].append(y[:, k])

        # F1 stats
        f1s = []
        for k in range(K):
            pred_k = torch.cat(train_preds[k])
            true_k = torch.cat(train_trues[k])
            f1s.append(binary_f1(pred_k, true_k))
        mean_train_f1 = float(np.mean(f1s))
        train_loss = total_loss / max(1, n_train)

        # -------- VAL --------
        model.eval()
        val_loss = 0.0
        n_val = 0

        val_preds = [[] for _ in range(K)]
        val_trues = [[] for _ in range(K)]

        with torch.no_grad():
            for x, t in tqdm(val_loader, desc=f"val ep {ep+1}", leave=False):
                x = x.to(device)
                t = t.to(device)

                out = model(x)

                raw_loss = crit(out, t)
                weighted_loss = raw_loss * var_weights
                loss = weighted_loss.mean()

                val_loss += loss.item() * x.size(0)
                n_val += x.size(0)

                p = (sigmoid(out) >= 0.5).cpu()
                y = (t >= 0.5).cpu()
                for k in range(K):
                    val_preds[k].append(p[:, k])
                    val_trues[k].append(y[:, k])

        f1s_val = []
        for k in range(K):
            pred_k = torch.cat(val_preds[k])
            true_k = torch.cat(val_trues[k])
            f1s_val.append(binary_f1(pred_k, true_k))
        mean_val_f1 = float(np.mean(f1s_val))
        val_loss = val_loss / max(1, n_val)

        print(f"ep {ep+1} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
              f"| train_F1 {mean_train_f1:.3f} | val_F1 {mean_val_f1:.3f}")


# ---------------------------- MAIN ----------------------------
def main():
    codebook_path = "StarLiteGAN/data/results/05-10_09-02-25/neuron_codebook_norm.npz"
    model_dir = os.path.dirname(codebook_path)
    h5_file = "StarLiteGAN/data/radioml_2018.hdf5"

    # ECOC targets + codebook
    soft_targets, codebook_group_names, codebook = load_soft_targets(codebook_path)
    K = soft_targets.shape[1]

    # variance per bit (importance weighting)
    var_weights = codebook.var(axis=0)

    # dataset
    selected_mods = ['32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC',
                     'GMSK', 'OQPSK','FM','64QAM','4ASK']
    selected_snrs = list(range(6, 32, 2))

    base_radio = RadioMLDataset(
        h5_file=h5_file,
        selected_mods=selected_mods,
        selected_snrs=selected_snrs,
        normalize=True,
        split='train',
    )

    base_grouped = GroupedLabeledWrapper(base_radio, selected_groups=codebook_group_names)
    print("Wrapper label_names:", base_grouped.label_names)
    print("Codebook class_names:", codebook_group_names)

    full_ds = ECOCDataset(base_grouped, soft_targets)

    # split
    n_total = len(full_ds)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # model
    model = ECOC40Model(K)
    print(f"\n=== training ECOC model with {K} bit classifiers ===")

    train_ecoc_model(
        model,
        train_loader,
        val_loader,
        epochs=10,
        base_lr=3e-4,
        device=device,
        var_weights=var_weights
    )

    OUT_PATH = os.path.join(model_dir, "ecoc_40bits_model.pth")
    torch.save(model.state_dict(), OUT_PATH)
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
