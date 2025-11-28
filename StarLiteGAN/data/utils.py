import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
from tqdm import tqdm

from prepData import RadioMLDataset, GroupedLabeledWrapper

class ConvBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

    def forward(self, x):
        return self.conv(x)

class ModulationClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.branches = nn.ModuleList([ConvBranch() for _ in range(8)])

        self.feature_layer = nn.Sequential(
            nn.Linear(128 * 8, 1024),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
        )

        # === Now only output real classes ===
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        features = [self.branches[i](x[:, i:i+1, :]) for i in range(8)]
        fused = torch.cat(features, dim=1)
        x = self.feature_layer(fused)
        return self.classifier(x)

    def extract_features(self, x):
        features = [self.branches[i](x[:, i:i+1, :]) for i in range(8)]
        fused = torch.cat(features, dim=1)
        return self.feature_layer(fused)

def train_classifier(model, dataset, device='cpu', epochs=20, batch_size=64, batches_per_epoch=None):
    from sklearn.metrics import confusion_matrix

    n_val = int(len(dataset) * 0.2)
    train_ds, val_ds = torch.utils.data.random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    num_classes = len(dataset.label_names)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    model.to(device)

    weight_tensor = None  # will update dynamically

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        num_batches = batches_per_epoch if batches_per_epoch is not None else len(train_loader)
        bar = tqdm(total=num_batches, desc=f"Epoch {epoch}/{epochs}", unit='batch')

        loader_iter = iter(train_loader)

        all_preds = []
        all_labels = []

        for batch_idx in range(num_batches):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                x, y = next(loader_iter)

            x, y = x.to(device), y.to(device)
            logits = model(x)

            if weight_tensor is not None:
                criterion = nn.CrossEntropyLoss(weight=weight_tensor)
            else:
                criterion = nn.CrossEntropyLoss()

            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            bar.set_postfix({'loss': f"{loss.item():.4f}"})
            bar.update(1)

            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y.detach().cpu().numpy())

        bar.close()
        avg_loss = total_loss / (num_batches * batch_size)
        print(f"Epoch {epoch}/{epochs} - Avg Loss: {avg_loss:.4f}")

        # === Dynamic Loss Reweighting ===
        model.eval()
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))

        row_sums = cm.sum(axis=1, keepdims=True) + 1e-6
        confusion_rates = cm / row_sums
        np.fill_diagonal(confusion_rates, 0.0)

        row_penalty = confusion_rates.sum(axis=1)
        col_penalty = confusion_rates.sum(axis=0)
        total_penalty = row_penalty + col_penalty

        class_weights = .1 + (total_penalty ** 2)
        class_weights = class_weights / np.mean(class_weights)

        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

        print(f"Updated Class Weights (Quadratic Confusion Driven): {class_weights}")



def evaluate_classifier(model, dataset, device='cpu', max_eval=5000, unknown_dataset=None, threshold=0.7):
    model.eval()

    # ---- Known data ----
    if len(dataset) > max_eval:
        subset = Subset(dataset, np.random.choice(len(dataset), max_eval, replace=False))
    else:
        subset = dataset
    loader = DataLoader(subset, batch_size=128, shuffle=False)

    all_feats, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            feats = model.extract_features(x).cpu().numpy()
            logits = model(x).cpu()

            # Softmax thresholding
            probs = torch.softmax(logits, dim=1)
            max_probs, preds = probs.max(dim=1)

            preds = preds.cpu().numpy()
            max_probs = max_probs.cpu().numpy()

            # Force unknown prediction if confidence too low
            unknown_class_idx = len(dataset.label_names)
            preds = np.where(max_probs < threshold, unknown_class_idx, preds)

            all_feats.append(feats)
            all_preds.append(preds)
            all_labels.append(y.numpy())

    feats = np.concatenate(all_feats)
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    label_names = dataset.label_names.copy()
    label_names.append('Unknown')  # manually add Unknown

    unknown_feats = None
    unknown_labels = None
    unknown_preds = None

    # ---- Unknown data ----
    if unknown_dataset is not None:
        unknown_loader = DataLoader(unknown_dataset, batch_size=128, shuffle=False)
        unknown_feats_all, unknown_logits_all = [], []
        with torch.no_grad():
            for x, _ in unknown_loader:
                x = x.to(device)
                feats_u = model.extract_features(x).cpu().numpy()
                logits_u = model(x).cpu()
                unknown_feats_all.append(feats_u)
                unknown_logits_all.append(logits_u)

        unknown_feats_all = np.concatenate(unknown_feats_all)
        unknown_logits_all = np.concatenate(unknown_logits_all)

        # Subsample unknowns
        num_known_classes = len(dataset.label_names)
        samples_per_class = feats.shape[0] // num_known_classes
        num_unknown_samples = min(len(unknown_feats_all), samples_per_class)

        idx = np.random.choice(len(unknown_feats_all), num_unknown_samples, replace=False)
        unknown_feats = unknown_feats_all[idx]
        unknown_logits = unknown_logits_all[idx]

        probs_u = torch.softmax(torch.tensor(unknown_logits), dim=1)
        max_probs_u, preds_u = probs_u.max(dim=1)

        preds_u = preds_u.numpy()
        max_probs_u = max_probs_u.numpy()

        unknown_class_idx = len(dataset.label_names)
        preds_u = np.where(max_probs_u < threshold, unknown_class_idx, preds_u)

        unknown_preds = preds_u
        unknown_labels = np.full((unknown_feats.shape[0],), unknown_class_idx)

    # ---- Merge known and unknown ----
    all_feats_final = feats
    all_labels_final = labels
    all_preds_final = preds

    if unknown_feats is not None:
        all_feats_final = np.vstack([feats, unknown_feats])
        all_labels_final = np.concatenate([labels, unknown_labels])
        all_preds_final = np.concatenate([preds, unknown_preds])

    # ---- Evaluation Metrics ----
    print("Test Metrics (on known classes only):")
    print(f"Acc={accuracy_score(labels, preds):.4f}, Prec={precision_score(labels, preds, average='macro'):.4f}, Rec={recall_score(labels, preds, average='macro'):.4f}, F1={f1_score(labels, preds, average='macro'):.4f}")

    # ---- Confusion Matrix ----
    print("Confusion Matrix (including Unknowns):")

    max_samples_for_cm = 5000
    if all_labels_final.shape[0] > max_samples_for_cm:
        idx_cm = np.random.choice(all_labels_final.shape[0], max_samples_for_cm, replace=False)
        cm_labels = all_labels_final[idx_cm]
        cm_preds = all_preds_final[idx_cm]
    else:
        cm_labels = all_labels_final
        cm_preds = all_preds_final

    cm = confusion_matrix(cm_labels, cm_preds, labels=list(range(len(label_names))))

    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-6)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_normalized, display_labels=label_names)
    disp.plot(cmap='viridis', xticks_rotation=45, values_format='.2f')
    plt.title('Normalized Confusion Matrix (with Unknowns)')
    plt.tight_layout()
    plt.show()

    # ---- t-SNE Visualization ----
    print("t-SNE on Extracted Features (with Unknowns):")
    idx = np.random.choice(all_feats_final.shape[0], min(all_feats_final.shape[0], 2000), replace=False)
    subset_feats = all_feats_final[idx]
    subset_labels = all_labels_final[idx]

    proj = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(subset_feats)

    plt.figure(figsize=(6, 5))
    for c in np.unique(subset_labels):
        marker = 'x' if label_names[c] == 'Unknown' else 'o'
        plt.scatter(proj[subset_labels == c, 0], proj[subset_labels == c, 1], alpha=0.5, label=label_names[c], marker=marker)
    plt.legend()
    plt.title('t-SNE of Extracted Features (with Unknowns)')
    plt.tight_layout()
    plt.show()


def threshold_sweep(model, known_dataset, unknown_dataset, device='cpu', thresholds=np.linspace(0.4, 0.95, 12), max_eval=5000, temperature=1.0):
    model.eval()

    known_loader = DataLoader(Subset(known_dataset, np.random.choice(len(known_dataset), min(max_eval, len(known_dataset)), replace=False)), batch_size=128, shuffle=False)
    unknown_loader = DataLoader(Subset(unknown_dataset, np.random.choice(len(unknown_dataset), min(max_eval, len(unknown_dataset)), replace=False)), batch_size=128, shuffle=False)

    all_results = []

    with torch.no_grad():
        known_logits, known_labels = [], []
        for x, y in known_loader:
            x = x.to(device)
            logits = model(x).cpu()
            known_logits.append(logits)
            known_labels.append(y)
        known_logits = torch.cat(known_logits, dim=0)
        known_labels = torch.cat(known_labels, dim=0)

        unknown_logits = []
        for x, _ in unknown_loader:
            x = x.to(device)
            logits = model(x).cpu()
            unknown_logits.append(logits)
        unknown_logits = torch.cat(unknown_logits, dim=0)

    for thresh in thresholds:
        # Apply temperature scaling
        probs_known = torch.softmax(known_logits / temperature, dim=1)
        max_probs_known, preds_known = probs_known.max(dim=1)

        known_pred_labels = preds_known.numpy()
        known_true_labels = known_labels.numpy()
        known_max_probs = max_probs_known.numpy()

        unknown_class_idx = len(set(known_true_labels))
        known_pred_labels = np.where(known_max_probs < thresh, unknown_class_idx, known_pred_labels)

        # Unknowns
        probs_unknown = torch.softmax(unknown_logits / temperature, dim=1)
        max_probs_unknown, preds_unknown = probs_unknown.max(dim=1)

        unknown_max_probs = max_probs_unknown.numpy()
        unknown_preds = preds_unknown.numpy()
        unknown_preds = np.where(unknown_max_probs < thresh, unknown_class_idx, unknown_preds)

        # Metrics
        known_mask = known_pred_labels != unknown_class_idx
        if known_mask.any():
            acc_known = accuracy_score(known_true_labels[known_mask], known_pred_labels[known_mask])
        else:
            acc_known = 0.0

        unknown_labels_true = np.full_like(unknown_preds, unknown_class_idx)
        unknown_recall = recall_score(unknown_labels_true, unknown_preds, average='macro', zero_division=0)

        all_results.append((thresh, acc_known, unknown_recall))

    thresholds, accs, recalls = zip(*all_results)

    # Plotting
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(thresholds, accs, marker='o')
    plt.xlabel('Threshold')
    plt.ylabel('Accuracy (Known Classes)')
    plt.title(f'Accuracy vs Threshold (T={temperature})')

    plt.subplot(1, 2, 2)
    plt.plot(thresholds, recalls, marker='o', color='orange')
    plt.xlabel('Threshold')
    plt.ylabel('Unknown Detection Rate (Recall)')
    plt.title(f'Unknown Recall vs Threshold (T={temperature})')

    plt.tight_layout()
    plt.show()

    best_thresh = thresholds[np.argmax(recalls)]
    print(f"\nBest threshold for Unknown Recall (T={temperature}): {best_thresh:.2f}")

    return thresholds, accs, recalls



if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ==== Choose the "unknown" group you want to hide during training ====
    unknown_group = 'Amplitude-Analog'  # <<<<<< change this line as needed

    # ==== List all available groups ====
    all_groups = [
        'Amplitude-Analog',
        'Amplitude-Digital',
        'APSK',
        'Frequency',
        'Phase-Basic',
        'Phase-Continuous',
        'Phase-High',
        'QAM'
    ]

    # ==== Build train/test groups ====
    train_groups = [g for g in all_groups if g != unknown_group]

    print(f"Training groups: {train_groups}")
    print(f"Unknown group (for anomaly): {unknown_group}")

    # ==== Load full raw RadioML dataset ====
    snrs = [26, 28, 30]
    mods = [
        'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK',
        '16PSK', '32PSK', '16APSK', '32APSK', '64APSK', '128APSK',
        '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
        'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
        'FM', 'GMSK', 'OQPSK'
    ]

    base_dataset = RadioMLDataset('data/radioml_2018.hdf5', mods, snrs, normalize=False)

    # ==== Wrap datasets ====
    grouped_train_ds = GroupedLabeledWrapper(base_dataset, selected_groups=train_groups)
    grouped_unknown_ds = GroupedLabeledWrapper(base_dataset, selected_groups=[unknown_group])

    print(f"Train samples: {len(grouped_train_ds)}")
    print(f"Unknown samples: {len(grouped_unknown_ds)}")

    # ==== Create model ====
    model = ModulationClassifier(num_classes=len(grouped_train_ds.label_names))

    # ==== Train normally ====
    train_classifier(model, grouped_train_ds, device, epochs=2, batch_size=64, batches_per_epoch=100)

    # ==== Evaluate including unknown samples ====
    print("\nEvaluating on Test Set with Unknowns:")
    evaluate_classifier(model, grouped_train_ds, device, unknown_dataset=grouped_unknown_ds)


    print("\nThreshold Sweep with Temperature Scaling (T=2.0):")
    threshold_sweep(model, grouped_train_ds, grouped_unknown_ds, device, temperature=2.0)