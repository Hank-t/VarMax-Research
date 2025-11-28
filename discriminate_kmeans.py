import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from openTSNE import TSNE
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

def train_classifier(model, dataset, device='cpu', epochs=20, batch_size=64, batches_per_epoch=None, unknown_group=None):
    import os
    import matplotlib.pyplot as plt
    from datetime import datetime
    from sklearn.metrics import confusion_matrix

    # === Generate timestamp ONCE ===
    timestamp = datetime.now().strftime("%H-%M_%m-%d-%y")
    save_dir = f"data/results/{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    print(f"Saving results to: {save_dir}")

    # === Setup training ===
    n_val = int(len(dataset) * 0.2)
    train_ds, val_ds = torch.utils.data.random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    num_classes = len(dataset.label_names)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    model.to(device)

    weight_tensor = None
    epoch_losses = []

    # === Training loop ===
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        num_batches = batches_per_epoch if batches_per_epoch is not None else len(train_loader)
        loader_iter = iter(train_loader)

        all_preds = []
        all_labels = []

        for batch_idx in tqdm(range(num_batches), desc=f"Epoch {epoch}/{epochs}", unit='batch'):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                x, y = next(loader_iter)

            x, y = x.to(device), y.to(device)
            logits = model(x)

            if weight_tensor is not None:
                criterion = nn.CrossEntropyLoss(weight=weight_tensor)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(y.cpu().numpy())

        avg_loss = total_loss / (num_batches * batch_size)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch}: Avg Loss = {avg_loss:.4f}")

        # === Dynamic Class Weight Update ===
        model.eval()
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))

        row_sums = cm.sum(axis=1, keepdims=True) + 1e-6
        confusion_rates = cm / row_sums
        np.fill_diagonal(confusion_rates, 0.0)

        penalties = confusion_rates.sum(axis=1) + confusion_rates.sum(axis=0)
        class_weights = 0.1 + (penalties ** 2)
        class_weights /= np.mean(class_weights)

        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

        print(f"Updated Class Weights: {class_weights}")

    # === Save model checkpoint ===
    if unknown_group is None:
        unknown_group = "UnknownGroup"

    safe_unknown_group = unknown_group.replace('/', '-')  # sanitize name if needed
    model_filename = f"{safe_unknown_group}-{epochs}.pt"
    model_path = os.path.join(save_dir, model_filename)

    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    # === Save Loss Over Time plot ===
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, epochs + 1), epoch_losses, marker='o')
    plt.title('Training Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Cross-Entropy Loss')
    plt.grid(True)
    plt.tight_layout()

    loss_plot_path = os.path.join(save_dir, f"LOT-{timestamp}.png")
    plt.savefig(loss_plot_path)
    plt.close()
    print(f"Loss curve saved to {loss_plot_path}")

    # === Return save_dir and timestamp ===
    return save_dir, timestamp

def evaluate_classifier(model, dataset, device='cuda', max_eval=5000, unknown_dataset=None,
                        cluster_percentile=95, save_dir=None, timestamp=None):
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.cluster import KMeans
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, silhouette_score
    from sklearn.manifold import TSNE
    from sklearn.model_selection import StratifiedShuffleSplit
    from torch.utils.data import DataLoader, Subset
    from umap import UMAP
    import seaborn as sns

    assert save_dir is not None and timestamp is not None
    model.eval()

    all_labels = np.array([dataset[i][1].item() for i in range(len(dataset))])
    n_classes = len(np.unique(all_labels))
    per_class = max_eval // n_classes

    sss = StratifiedShuffleSplit(n_splits=1, test_size=per_class * n_classes, random_state=42)
    for _, idx in sss.split(np.zeros(len(all_labels)), all_labels):
        eval_idx = idx
    subset = Subset(dataset, eval_idx)

    loader = DataLoader(subset, batch_size=128, shuffle=False)
    known_feats, known_logits, known_labels = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            known_feats.append(model.extract_features(x).cpu().numpy())
            known_logits.append(model(x).cpu().numpy())
            known_labels.append(y.numpy())
    known_feats = np.concatenate(known_feats)
    known_logits = np.concatenate(known_logits)
    known_labels = np.concatenate(known_labels)
    known_preds = known_logits.argmax(axis=1)

    if unknown_dataset:
        unknown_loader = DataLoader(unknown_dataset, batch_size=128, shuffle=False)
        unknown_feats = []
        unknown_logits = []
        with torch.no_grad():
            for x, _ in unknown_loader:
                x = x.to(device)
                unknown_feats.append(model.extract_features(x).cpu().numpy())
                unknown_logits.append(model(x).cpu().numpy())
        unknown_feats = np.concatenate(unknown_feats)
        unknown_feats = unknown_feats[:len(known_feats) // n_classes]
        unknown_logits = np.concatenate(unknown_logits)[:len(unknown_feats)]
        unknown_preds = unknown_logits.argmax(axis=1)
        unknown_labels = np.full(len(unknown_feats), fill_value=n_classes)
    else:
        unknown_feats = np.zeros((0, known_feats.shape[1]))
        unknown_preds = np.zeros((0,), dtype=int)
        unknown_labels = np.zeros((0,), dtype=int)

    all_feats = np.vstack([known_feats, unknown_feats])
    all_labels = np.concatenate([known_labels, unknown_labels])
    all_preds = np.concatenate([known_preds, unknown_preds])

    best_k, best_score = None, -1
    k_range = range(n_classes, 4 * n_classes + 1)
    for k in k_range:
        try:
            trial_kmeans = KMeans(n_clusters=k, n_init='auto', random_state=42).fit(known_feats)
            score = silhouette_score(known_feats, trial_kmeans.labels_)
            print(f"[INFO] k={k} → silhouette={score:.4f}")
            if score > best_score:
                best_k = k
                best_score = score
        except Exception:
            continue

    print(f"[INFO] Selected best_k = {best_k} with silhouette = {best_score:.4f}")
    kmeans = KMeans(n_clusters=best_k, n_init='auto', random_state=42).fit(known_feats)
    centroids = kmeans.cluster_centers_
    labels = kmeans.predict(known_feats)

    dists_all = np.linalg.norm(all_feats[:, None, :] - centroids[None, :, :], axis=2)
    min_dists = np.min(dists_all, axis=1)
    assigned_clusters = np.argmin(dists_all, axis=1)

    cluster_thresholds = {}
    for cluster_id in range(best_k):
        cluster_dists = np.linalg.norm(known_feats[labels == cluster_id] - centroids[cluster_id], axis=1)
        cluster_thresholds[cluster_id] = np.percentile(cluster_dists, cluster_percentile)

    is_anomaly = np.array([
        dists_all[i, assigned_clusters[i]] > cluster_thresholds[assigned_clusters[i]]
        for i in range(len(all_feats))
    ])
    all_preds[is_anomaly] = n_classes

    label_names = dataset.label_names + ['Unknown']
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(label_names)))
    cm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-6)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(cmap='viridis', xticks_rotation=45, values_format=".2f")
    plt.title("Confusion Matrix (Model Predictions + Anomaly Detection)")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"CMX-Latent-{timestamp}.png"))
    plt.close()

    tsne_proj = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(all_feats)
    plt.figure(figsize=(6, 5))
    for c in np.unique(all_labels):
        label = label_names[c]
        marker = 'x' if label == 'Unknown' else 'o'
        color = 'gray' if label == 'Unknown' else None
        plt.scatter(tsne_proj[all_labels == c, 0], tsne_proj[all_labels == c, 1],
                    label=label, marker=marker, alpha=0.4, c=color)
    plt.scatter(tsne_proj[is_anomaly, 0], tsne_proj[is_anomaly, 1],
                c='black', marker='X', s=80, label='Pred: Unknown', zorder=10)
    plt.legend()
    plt.title("t-SNE with Model + KMeans-Based Anomaly Detection")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"t-SNE-Latent-{timestamp}.png"))
    plt.close()
    import pandas as pd
    from sklearn.metrics import f1_score, recall_score

    # === Binary Classification: Known vs Unknown ===
    true_is_known = all_labels != n_classes
    pred_is_known = all_preds != n_classes

    f1 = f1_score(true_is_known, pred_is_known, average='macro', zero_division=0)
    known_acc = recall_score(true_is_known, pred_is_known, pos_label=True, zero_division=0)
    unknown_acc = recall_score(~true_is_known, ~pred_is_known, pos_label=True, zero_division=0)

    print("\n[Open-Set Metrics]")
    print(f"F1 Score (Known vs Unknown): {f1:.4f}")
    print(f"Known Detection Accuracy:    {known_acc:.4f}")
    print(f"Unknown Detection Accuracy:  {unknown_acc:.4f}")

    # === Save to CSV ===
    csv_path = os.path.join(save_dir, f"open_set_metrics-{timestamp}.csv")
    pd.DataFrame([{
        "F1_Score": f1,
        "Known_Accuracy": known_acc,
        "Unknown_Accuracy": unknown_acc
    }]).to_csv(csv_path, index=False)
    print(f"[Saved] Open-set metrics to {csv_path}")


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ==== List all available groups ====
    all_groups = ['4ASK','32PSK', '16APSK','64QAM','AM-SSB-WC','AM-DSB-WC','FM', 'OQPSK','GMSK']

    for i in all_groups:
        unknown_group=i
        # ==== Build train/test groups ====
        train_groups = [g for g in all_groups if g != unknown_group]

        print(f"Training groups: {train_groups}")
        print(f"Unknown group (for anomaly): {unknown_group}")

        # ==== Load full raw RadioML dataset ====
        snrs = [26, 28, 30]
        mods = ['4ASK','32PSK', '16APSK','64QAM','AM-SSB-WC','AM-DSB-WC','FM', 'OQPSK','GMSK']


        base_dataset = RadioMLDataset('StarLiteGAN/data/radioml_2018.hdf5', mods, snrs, normalize=False)

        # ==== Wrap datasets ====
        grouped_train_ds = GroupedLabeledWrapper(base_dataset, selected_groups=train_groups)
        grouped_unknown_ds = GroupedLabeledWrapper(base_dataset, selected_groups=[unknown_group])

        print(f"Train samples: {len(grouped_train_ds)}")
        print(f"Unknown samples: {len(grouped_unknown_ds)}")

        # ==== Create model ====
        model = ModulationClassifier(num_classes=len(grouped_train_ds.label_names))

        # ==== Train normally ====
        save_dir, timestamp = train_classifier(model, grouped_train_ds, device, epochs=20, batch_size=64, batches_per_epoch=100, unknown_group=unknown_group)

        # ==== Evaluate including unknown samples ====
        print("\nEvaluating on Test Set with Unknowns:")
        evaluate_classifier(model, grouped_train_ds, device, unknown_dataset=grouped_unknown_ds, save_dir=save_dir, timestamp=timestamp)
