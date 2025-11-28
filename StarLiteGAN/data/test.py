import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset, Dataset
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score
from collections import Counter

from discriminate_kmeans import WaveformDiscriminator
from prepData_kmeans import RadioMLDataset

# ====== Configuration =======
batch_size    = 32
num_epochs    = 20
learning_rate = 1e-3
device        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ====== Specify your index ranges =======
closed_ranges     = [(12*106496-1, 16*106496-1, 50)] 
open_train_ranges = [(7*106496-1,11*106496-1, 50),(21*106496-1,23*106496-1,50)] #aspks 8-11
open_test_ranges  = [(0*106496-1,6*106496-1,50),(17*106496-1,20*106496-1,50)] #qams 12-16

def gen_indices(ranges):
    idx = []
    for start, stop, step in ranges:
        idx.extend(range(start, stop, step))
    return idx

closed_idx     = gen_indices(closed_ranges)
open_train_idx = gen_indices(open_train_ranges)
open_test_idx  = gen_indices(open_test_ranges)

# ====== Dataset wrapper =======
class LabeledRadioMLDataset(Dataset):
    def __init__(self, h5, idx_list, normalize, label):
        self.base  = RadioMLDataset(h5, idx_list, normalize=normalize)
        self.label = float(label)
    def __len__(self):
        return len(self.base)
    def __getitem__(self, i):
        x = self.base[i]      # [2,1024]
        return x, self.label

# ====== Build datasets & loaders =======
closed_ds       = LabeledRadioMLDataset('data/radioml_2018.hdf5', closed_idx,     True, 1.0)
open_train_ds   = LabeledRadioMLDataset('data/radioml_2018.hdf5', open_train_idx, True, 0.0)
open_test_ds    = LabeledRadioMLDataset('data/radioml_2018.hdf5', open_test_idx,  True, 0.0)

train_ds        = ConcatDataset([closed_ds, open_train_ds])
train_loader    = DataLoader(train_ds,        batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
closed_loader   = DataLoader(closed_ds,       batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
open_train_loader = DataLoader(open_train_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
open_test_loader  = DataLoader(open_test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

print(f"Train closed/open: {len(closed_ds)}/{len(open_train_ds)}  Test open held‑out: {len(open_test_ds)}")

# ====== Model, Loss, Optimizer, Scheduler =======
model     = WaveformDiscriminator().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

# ====== Training =======
def train():
    model.train()
    for e in range(1, num_epochs+1):
        total_loss = 0.0
        lr = optimizer.param_groups[0]['lr']
        pbar = tqdm(train_loader, desc=f"Epoch {e}/{num_epochs} LR={lr:.1e}")
        for i, (x, y) in enumerate(pbar):
            x = x.to(device); y = y.view(-1,1).to(device)
            logits = model(x)
            loss   = criterion(logits, y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{total_loss/(i+1):.4f}")
        print(f"Epoch {e}: Avg Loss={total_loss/len(train_loader):.6f} LR={lr:.1e}")
        torch.save(model.state_dict(), f'checkpoints/disc_epoch{e}.pth')
        scheduler.step()

# ====== Evaluation helper =======
@torch.no_grad()
def evaluate(loader):
    model.eval()
    scores, truths = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs  = torch.sigmoid(logits).cpu().numpy().flatten()
        scores.extend(probs)
        truths.extend(y.numpy().flatten())
    return np.array(scores), np.array(truths)

# ====== Run =======
if __name__ == "__main__":
    os.makedirs('checkpoints', exist_ok=True)
    train()

    # evaluate each set
    sc_closed, y_closed   = evaluate(closed_loader)
    sc_otrain, y_otrain   = evaluate(open_train_loader)
    sc_otest, y_otest     = evaluate(open_test_loader)
    sc_mix, y_mix         = evaluate(train_loader)

import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from collections import Counter

# … after you’ve computed sc_closed, y_closed, sc_otrain, y_otrain, sc_otest, y_otest, sc_mix, y_mix …

# 1) Closed‐train (only normals)
print("\n===== Closed‑train (normal only) =====")
n_closed = len(sc_closed)
print(f"Total samples: {n_closed}   Label distribution: {{1:{n_closed}}}")
print(f"Scores    : mean={sc_closed.mean():.4f}, std={sc_closed.std():.4f}, "
      f"min={sc_closed.min():.4f}, max={sc_closed.max():.4f}")
# all should be >=0.5 for normals
correct_rate = (sc_closed >= 0.5).mean()
print(f"Correct‑rate (score>=0.5): {correct_rate*100:.2f}%")

# 2) Open‑train (anomalies seen during training)
print("\n===== Open‑train (anomalies only) =====")
n_otrain = len(sc_otrain)
print(f"Total samples: {n_otrain}   Label distribution: {{0:{n_otrain}}}")
print(f"Scores    : mean={sc_otrain.mean():.4f}, std={sc_otrain.std():.4f}, "
      f"min={sc_otrain.min():.4f}, max={sc_otrain.max():.4f}")
# anomalies should be <0.5 to detect
det_rate_train = (sc_otrain < 0.5).mean()
print(f"Detection‑rate (score<0.5): {det_rate_train*100:.2f}%")

# 3) Open‑test (held‑out anomalies)
print("\n===== Open‑test (held‑out anomalies) =====")
n_otest = len(sc_otest)
print(f"Total samples: {n_otest}   Label distribution: {{0:{n_otest}}}")
print(f"Scores    : mean={sc_otest.mean():.4f}, std={sc_otest.std():.4f}, "
      f"min={sc_otest.min():.4f}, max={sc_otest.max():.4f}")
det_rate_test = (sc_otest < 0.5).mean()
print(f"Detection‑rate (score<0.5): {det_rate_test*100:.2f}%")

# 4) Mixed‑train (closed + open_train) – full metrics
print("\n===== Mixed‑train (closed + open_train) =====")
n_mix = len(sc_mix)
dist = Counter(y_mix.astype(int))
print(f"Total samples: {n_mix}   Label distribution: {dist}")
print(f"Scores    : mean={sc_mix.mean():.4f}, std={sc_mix.std():.4f}, "
      f"min={sc_mix.min():.4f}, max={sc_mix.max():.4f}")

preds = (sc_mix >= 0.5).astype(int)
acc   = (preds == y_mix).mean()
auc   = roc_auc_score(y_mix, sc_mix)
prec  = precision_score(y_mix, preds, pos_label=1)
rec   = recall_score(y_mix, preds, pos_label=1)
f1    = f1_score(y_mix, preds, pos_label=1)

print(f"Accuracy : {acc*100:.2f}%   ROC‑AUC : {auc:.4f}")
print(f"Precision: {prec:.4f}   Recall : {rec:.4f}   F1 : {f1:.4f}")