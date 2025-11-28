import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from prepData import RadioMLDataset, GroupedLabeledWrapper
from ecoc_40_separate_classifiers_f1 import ECOC40Model   # NEW backbone model

# ----------------------------------------------------
# Load soft ECOC codebook
# ----------------------------------------------------
def load_soft_codebook(path, alpha=1.5):
    d = np.load(path, allow_pickle=True)
    raw = d["codebook"].astype(np.float32)       # [C, K]
    names = [str(c) for c in d["class_names"]]   # list of classes
    soft = 0.5 * (1.0 + np.tanh(alpha * raw))
    return torch.tensor(soft, dtype=torch.float32), names


# ----------------------------------------------------
# Distance Metrics
# ----------------------------------------------------
def dist_l1(probs, cw):
    return torch.sum(torch.abs(probs - cw))

def dist_l1_weighted(probs, cw):
    diff = torch.abs(probs - cw)
    conf = torch.maximum(probs, 1 - probs)
    return torch.sum(conf * diff)

def dist_l2(probs, cw):
    return torch.norm(probs - cw)

def dist_l2_sqinput(probs, cw):
    diff = probs - cw
    sq = diff * diff
    return torch.norm(sq)

def dist_bce(probs, cw):
    eps = 1e-9
    return torch.sum(-(cw * torch.log(probs+eps) +
                      (1-cw) * torch.log(1-probs+eps)))

def dist_kl(probs, cw):
    eps = 1e-9
    p = cw
    q = probs
    return torch.sum(p * torch.log((p+eps)/(q+eps)) +
                     (1-p)*torch.log((1-p+eps)/(1-q+eps)))

def dist_maxbit(probs, cw):
    return torch.max(torch.abs(probs - cw))

DIST_FUNCS = {
    # "L1": dist_l1,
    # "L1_weighted": dist_l1_weighted,
    # "L2": dist_l2,
    "L2_sqinput": dist_l2_sqinput,
    # "BCE": dist_bce,
    # "KL": dist_kl,
    # "MAXBIT": dist_maxbit,
}


# ----------------------------------------------------
# Predict class index + UNKNOWN via SUM of distances
# ----------------------------------------------------
def predict_with_metric(probs, codebook, metric_fn, threshold):
    """
    Returns:
        pred_idx: int in [0..C-1] or 'unknown'
        sum_dist: float, SUM of distances to all class codewords

    UNKNOWN if sum_dist > threshold.
    """
    C = codebook.shape[0]
    d = torch.stack([metric_fn(probs, codebook[i]) for i in range(C)])  # [C]
    min_dist, idx = torch.min(d, dim=0)
    sum_dist = torch.sum(d).item()

    if sum_dist < threshold:
        return "unknown", sum_dist

    return int(idx.item()), sum_dist


# ----------------------------------------------------
# MAIN
# ----------------------------------------------------
def main():

    # ---------- paths and params ----------
    codebook_path = "StarLiteGAN/data/results/05-10_09-02-25/neuron_codebook_norm.npz"
    model_path    = "StarLiteGAN/data/results/05-10_09-02-25/ecoc_40bits_model_qam_goat.pth"
    h5_file       = "StarLiteGAN/data/radioml_2018.hdf5"

    # threshold now applies to SUM of distances
    UNKNOWN_THRESHOLD = 6
    MAX_SAMPLES       = 4000
    BATCH_SIZE        = 128

    # ---------- load codebook ----------
    soft_codebook, class_names = load_soft_codebook(codebook_path)
    C, K = soft_codebook.shape
    print("Codebook classes:", class_names)

    # ---------- load model ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ECOC40Model(K).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    soft_codebook = soft_codebook.to(device)

    print("Eval threshold (sum-dist) =", UNKNOWN_THRESHOLD)
    print("Max samples =", MAX_SAMPLES)

    # ---------- dataset ----------
    selected_mods = [
        '32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC',
        'GMSK', 'OQPSK','FM','64QAM','4ASK'
    ]
    selected_snrs = list(range(6, 32, 2))

    base_radio = RadioMLDataset(
        h5_file=h5_file,
        selected_mods=selected_mods,
        selected_snrs=selected_snrs,
        normalize=True,
        split='train'
    )

    base_grouped = GroupedLabeledWrapper(base_radio, selected_groups=None)
    group_label_names = base_grouped.label_names

    loader = DataLoader(
        base_grouped,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    # ---------- evaluation buffers ----------
    results = {name: {"y_true": [], "y_pred": [], "distances": []}
               for name in DIST_FUNCS.keys()}

    # ---------- evaluation loop ----------
    print("Evaluating across metrics...")
    count = 0

    for x_batch, y_batch in tqdm(loader):

        if count >= MAX_SAMPLES:
            break

        x_batch = x_batch.to(device)
        with torch.no_grad():
            logits = model(x_batch)
            probs_batch = torch.sigmoid(logits)

        for probs, y in zip(probs_batch, y_batch):

            if count >= MAX_SAMPLES:
                break

            group_idx  = int(y.item())
            group_name = group_label_names[group_idx]

            if group_name in class_names:
                true_idx = class_names.index(group_name)
            else:
                true_idx = C   # TRUE UNKNOWN

            # evaluate all distance metrics
            for metric_name, metric_fn in DIST_FUNCS.items():

                pred_idx, sum_dist = predict_with_metric(
                    probs, soft_codebook, metric_fn, UNKNOWN_THRESHOLD
                )

                if pred_idx == "unknown":
                    pred_idx = C

                results[metric_name]["y_true"].append(true_idx)
                results[metric_name]["y_pred"].append(pred_idx)
                results[metric_name]["distances"].append(sum_dist)

            count += 1

    print(f"Evaluated {count} samples.")

    # -----------------------------------------------------------
    # Point-cloud plots of per-sample SUM distances for each metric
    # -----------------------------------------------------------
    for metric_name, R in results.items():

        print(f"\nPlotting: {metric_name}")

        labels_plot = class_names + ["UNKNOWN"]
        C_plus_1 = C + 1

        # arrays of true class index and distance for this metric
        true_arr = np.array(R["y_true"], dtype=int)      # 0..C (C = unknown)
        dist_arr = np.array(R["distances"], dtype=float)

        plt.figure(figsize=(14, 6))

        # color per class (including UNKNOWN)
        palette = sns.color_palette("tab10", C_plus_1)

        for ci in range(C_plus_1):
            mask = (true_arr == ci)
            if not np.any(mask):
                continue

            y_vals = dist_arr[mask]

            # jittered x so points don’t sit on a single vertical line
            x_center = float(ci)
            x_vals = x_center + (np.random.rand(mask.sum()) - 0.5) * 0.25

            plt.scatter(
                x_vals,
                y_vals,
                s=6,
                alpha=0.35,
                color=palette[ci],
                label=labels_plot[ci],
            )

        plt.xticks(range(C_plus_1), labels_plot, rotation=45, ha='right')
        plt.ylabel("Sum of distances to all classes")
        plt.title(f"Distance Sum Distribution ({metric_name})")
        plt.legend(loc="upper center", ncol=4, fontsize=8, frameon=False)
        plt.tight_layout()
        plt.savefig(f"ecoc_dist_{metric_name}.png", dpi=200)
        plt.close()


    # -----------------------------------------------------------
    # Confusion matrices
    # -----------------------------------------------------------
    for metric_name, R in results.items():

        cm = confusion_matrix(R["y_true"], R["y_pred"],
                              labels=list(range(C+1)))

        labels_plot = class_names + ["UNKNOWN"]

        plt.figure(figsize=(12,10))
        sns.heatmap(
            cm,
            xticklabels=labels_plot,
            yticklabels=labels_plot,
            annot=False,
            cmap="Blues",
            square=True
        )
        plt.title(f"ECOC Confusion Matrix ({metric_name})")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(f"ecoc_cm_{metric_name}.png", dpi=200)
        plt.close()

        print(f"Saved ecoc_cm_{metric_name}.png")

    print("\n=== All metrics evaluated and saved. ===")


if __name__ == "__main__":
    main()
