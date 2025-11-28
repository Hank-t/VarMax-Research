import torch
import os
from datetime import datetime
from prepData import RadioMLDataset, GroupedLabeledWrapper
from discriminate import ModulationClassifier  # your classifier class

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

MODEL_PATH = "data/results/23-01_06-15-25/GMSK-20.pt"  # <-- Update as needed
DATA_PATH = "data/radioml_2018.hdf5"
UNKNOWN_GROUP = "GMSK"                                # <-- Update as needed
SAVE_DIR = os.path.dirname(MODEL_PATH)
TIMESTAMP = os.path.basename(SAVE_DIR)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_EVAL = 5000

# ==== GROUP SETUP ====
all_groups = ['4ASK', '32PSK', '16APSK', '64QAM', 'AM-SSB-WC', 'AM-DSB-WC', 'FM', 'OQPSK', 'GMSK']
train_groups = [g for g in all_groups if g != UNKNOWN_GROUP]

# ==== DATASET SETUP ====
snrs = [26, 28, 30]
mods = all_groups  # these are used to filter actual modulations in the base dataset

base_dataset = RadioMLDataset(DATA_PATH, mods, snrs, normalize=False)
known_dataset = GroupedLabeledWrapper(base_dataset, selected_groups=train_groups)
unknown_dataset = GroupedLabeledWrapper(base_dataset, selected_groups=[UNKNOWN_GROUP])

print(f"Training groups (used during training): {train_groups}")
print(f"Unknown group (held out for anomaly detection): {UNKNOWN_GROUP}")
print(f"Known classes: {known_dataset.label_names}")
print(f"Model output dimension should be: {len(known_dataset.label_names)}")

# ==== MODEL SETUP ====
model = ModulationClassifier(num_classes=len(known_dataset.label_names))
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.to(DEVICE)

# ==== EVALUATE ====
evaluate_classifier(model=model,
                    dataset=known_dataset,
                    device=DEVICE,
                    max_eval=MAX_EVAL,
                    unknown_dataset=unknown_dataset,
                    save_dir=SAVE_DIR,
                    timestamp=TIMESTAMP)