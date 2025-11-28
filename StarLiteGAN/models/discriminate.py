import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from prepData import RadioMLDataset
from tqdm import tqdm

class ModulationClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        def conv_branch(input_channels, kernel_size=5):
            return nn.Sequential(
                nn.Conv1d(input_channels, 64, kernel_size=kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(64),
                nn.LeakyReLU(0.1),
                nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm1d(128),
                nn.LeakyReLU(0.1),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten()
            )

        self.time_branch = conv_branch(2)
        self.freq_branch = conv_branch(2)
        self.dct_branch = conv_branch(2)
        self.wavelet_branch = conv_branch(2)

        self.constellation_branch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Linear(128*4 + 64, 512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, xt, xf, xc, wavelet, constellation):
        fused = self.extract_features(xt, xf, xc, wavelet, constellation)
        return self.classifier(fused)

    def extract_features(self, xt, xf, xc, wavelet, constellation):
        f_time = self.time_branch(xt)
        f_freq = self.freq_branch(xf)
        f_dct = self.dct_branch(xc)
        f_wavelet = self.wavelet_branch(wavelet)
        f_constellation = self.constellation_branch(constellation)
        return torch.cat([f_time, f_freq, f_dct, f_wavelet, f_constellation], dim=1)

class LabeledWrapper(Dataset):
    def __init__(self, base_dataset, selected_mods):
        self.base = base_dataset
        self.selected_mods = selected_mods
        self.label_names = selected_mods

        mod_map = {mod: i for i, mod in enumerate(selected_mods)}
        full_mod_list = [
            'OOK','4ASK','8ASK','BPSK','QPSK','8PSK',
            '16PSK','32PSK','16APSK','32APSK','64APSK','128APSK',
            '16QAM','32QAM','64QAM','128QAM','256QAM',
            'AM-SSB-WC','AM-SSB-SC','AM-DSB-WC','AM-DSB-SC',
            'FM','GMSK','OQPSK']

        self.valid_indices = []
        self.labels = []
        for pos, global_idx in enumerate(self.base.indices):
            mod_idx = np.argmax(self.base.labels[global_idx])
            mod_name = full_mod_list[mod_idx]
            if mod_name in mod_map:
                self.valid_indices.append(pos)
                self.labels.append(mod_map[mod_name])

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        base_pos = self.valid_indices[idx]
        result = self.base[base_pos]

        if not isinstance(result, (tuple, list)) or len(result) != 5:
            raise TypeError(f"Expected tuple of 5 domains from base dataset, got {type(result)} with length {len(result)}")

        xt, xf, xc, wavelet, constellation = result

        def to_tensor(x):
            if isinstance(x, np.ndarray):
                return torch.from_numpy(x).float()
            if isinstance(x, torch.Tensor):
                return x.float()
            raise TypeError(f"Unsupported type {type(x)} in domain conversion")

        xt = to_tensor(xt)
        xf = to_tensor(xf)
        xc = to_tensor(xc)
        wavelet = to_tensor(wavelet)
        constellation = to_tensor(constellation)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return (xt, xf, xc, wavelet, constellation, label)

def train_classifier(model, dataset, device='cpu', epochs=20):
    from torch.utils.data import DataLoader, random_split
    from tqdm import tqdm
    n_val = int(len(dataset) * 0.2)
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    model.to(device)
    for e in range(1, epochs + 1):
        model.train()
        torch.autograd.set_detect_anomaly(True)
        total_loss = 0.0
        import sys
        bar = tqdm(train_loader, desc=f"Epoch {e}/{epochs}", ascii=True, dynamic_ncols=True, file=sys.stdout)
        for batch in bar:
            if isinstance(batch, (tuple, list)) and len(batch) == 6:
                xt, xf, xc, wavelet, constellation, y = batch
            else:
                raise ValueError("Expected a batch of 6 elements: (xt, xf, xc, wavelet, constellation, label)")
            xt, xf, xc, wavelet, constellation, y = [t.to(device) for t in (xt, xf, xc, wavelet, constellation, y)]
            preds = model(xt, xf, xc, wavelet, constellation)
            loss = criterion(preds, y)
            if torch.isnan(loss) or torch.isinf(loss):
                print("NaN or Inf detected in loss. Skipping this batch.")
                continue
            optimizer.zero_grad()
            try:
                loss.backward()
            except RuntimeError as e:
                print(f"Error during backprop: {e}")
                continue
            optimizer.step()
            total_loss += loss.item() * xt.size(0)
            bar.set_postfix({"loss": f"{loss.item():.4f}"})
        print(f"Epoch {e} avg loss: {total_loss / len(train_ds):.4f}")

def evaluate_classifier(model, dataset, device='cpu', max_eval=5000):
    model.eval()
    if len(dataset) > max_eval:
        idxs = np.random.choice(len(dataset), max_eval, replace=False)
        subset = Subset(dataset, idxs)
    else:
        subset = dataset
    loader = DataLoader(subset, batch_size=128, shuffle=False, num_workers=0)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for xt, xf, xc, wavelet, constellation, y in loader:
            xt, xf, xc, wavelet, constellation, y = [t.to(device) for t in (xt, xf, xc, wavelet, constellation, y)]
            preds = model(xt, xf, xc, wavelet, constellation).argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    print(f"Acc: {accuracy_score(labels, preds):.4f}, "
          f"Prec: {precision_score(labels, preds, average='macro'):.4f}, "
          f"Rec: {recall_score(labels, preds, average='macro'):.4f}, "
          f"F1: {f1_score(labels, preds, average='macro'):.4f}")

    cm = confusion_matrix(labels, preds)
    ConfusionMatrixDisplay(cm, display_labels=dataset.label_names).plot(xticks_rotation=45)
    plt.tight_layout(); plt.show()

    # t-SNE Embedding Visualization
    all_feats = []
    all_labels = []
    with torch.no_grad():
        for xt, xf, xc, wavelet, constellation, y in loader:
            xt, xf, xc, wavelet, constellation = [t.to(device) for t in (xt, xf, xc, wavelet, constellation)]
            features = model.extract_features(xt, xf, xc, wavelet, constellation)
            all_feats.append(features.cpu().numpy())
            all_labels.append(y.numpy())

    feats = np.concatenate(all_feats)
    labels = np.concatenate(all_labels)

    idxs = np.random.choice(feats.shape[0], min(2000, feats.shape[0]), replace=False)
    proj = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(feats[idxs])

    plt.figure(figsize=(6,5))
    for c in np.unique(labels):
        plt.scatter(proj[labels[idxs]==c,0], proj[labels[idxs]==c,1], alpha=0.5, label=dataset.label_names[c])
    plt.legend(); plt.title('t-SNE Projection'); plt.tight_layout(); plt.show()

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    mods = [
        'OOK', '4ASK', '32PSK', '128APSK', '256QAM',
        'AM-SSB-WC', 'FM', 'GMSK', 'OQPSK'
    ]
    snrs = [26, 28, 30]

    dataset = RadioMLDataset('data/radioml_2018.hdf5', mods, snrs, normalize=False)
    wrapped_ds = LabeledWrapper(dataset, selected_mods=mods)

    model = ModulationClassifier(num_classes=len(mods))
    train_classifier(model, wrapped_ds, device, epochs=1)
    print("\nEvaluating on Test Set:")
    evaluate_classifier(model, wrapped_ds, device)