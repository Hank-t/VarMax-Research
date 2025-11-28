import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm
from discriminate import ModulationClassifier
from prepData import RadioMLDataset, GroupedLabeledWrapper
from sklearn.manifold import TSNE


def compute_varmax_flags(top2, var, energy, thresholds, pred_labels):
    """
    - TOP-2:    float            (accept if top2 >= T)
    - VAR:      dict[int]->(lo,hi)
    - ENERGY:   dict[int]->(lo,hi) (optional)
    """
    # --- TOP-2 (single GLOBAL threshold) ---
    t2_thr = float(thresholds['top2'])
    is_known = (top2 >= t2_thr)

    # --- VAR (banded) ---
    ambiguous = ~is_known
    var_bounds = np.array([thresholds['var'][int(c)] for c in pred_labels], dtype=float)
    v_lo, v_hi = var_bounds[:, 0], var_bounds[:, 1]
    is_known[ambiguous] |= ((var >= v_lo) & (var <= v_hi))[ambiguous]

    # --- ENERGY (banded, optional) ---
    if 'energy' in thresholds and len(thresholds['energy']) > 0:
        ambiguous = ~is_known
        e_bounds = np.array([thresholds['energy'][int(c)] for c in pred_labels], dtype=float)
        e_lo, e_hi = e_bounds[:, 0], e_bounds[:, 1]
        is_known[ambiguous] |= ((energy >= e_lo) & (energy <= e_hi))[ambiguous]

    return is_known




def apply_varmax_logic(model, inputs, device, temperature, thresholds, unknown_class_idx,
                       return_logits=False, return_scores=False):
    model.eval()
    inputs = inputs.to(device)

    with torch.no_grad():
        features = model.extract_features(inputs).cpu().numpy()
        logits = model(inputs).cpu().numpy()

        # scaled probs, top-2 gap
        scaled_logits = logits / temperature
        probs = torch.softmax(torch.tensor(scaled_logits), dim=1).numpy()
        sorted_probs = np.sort(probs, axis=1)
        top2 = sorted_probs[:, -1] - sorted_probs[:, -2]

        # variance (same formula you were using), energy
        abs_logits = np.abs(logits)
        logit_var = np.var(abs_logits - abs_logits.mean(axis=1, keepdims=True), axis=1)
        energy = (temperature * torch.logsumexp(torch.tensor(scaled_logits), dim=1)).numpy()

        # flags + unknown remap
        pred_labels = np.argmax(logits, axis=1)
        is_known = compute_varmax_flags(top2, logit_var, energy, thresholds, pred_labels)
        pred_labels_out = pred_labels.copy()
        pred_labels_out[~is_known] = unknown_class_idx

    out = [pred_labels_out, features]
    if return_logits:
        out.append(logits)
    if return_scores:
        out.append({'var': logit_var, 'energy': energy, 'top2': top2})
    return tuple(out)



def log_iteration_f1(iteration, known_macro_f1, unknown_f1,
                     known_detect, unknown_detect,
                     save_dir=None):
    """
    Append or update a row keyed by 'iteration' with provided metrics.
    Creates a CSV in save_dir called f1_score_log-<foldername>.csv
    """
    if save_dir is None:
        save_dir = os.getcwd()
    os.makedirs(save_dir, exist_ok=True)

    folder_name = os.path.basename(os.path.normpath(save_dir))
    log_path = os.path.join(save_dir, f"f1_score_log-{folder_name}.csv")

    if os.path.exists(log_path):
        try:
            df = pd.read_csv(log_path)
        except Exception:
            df = pd.DataFrame(columns=["iteration",
                                       "known_macro_f1", "unknown_f1",
                                       "known_detect", "unknown_detect"])
    else:
        df = pd.DataFrame(columns=["iteration",
                                   "known_macro_f1", "unknown_f1",
                                   "known_detect", "unknown_detect"])

    # Ensure columns exist
    for col, dtype in [("iteration", int),
                       ("known_macro_f1", float),
                       ("unknown_f1", float),
                       ("known_detect", float),
                       ("unknown_detect", float)]:
        if col not in df.columns:
            df[col] = pd.Series(dtype=dtype)

    # Upsert row
    mask = (df["iteration"] == int(iteration)) if not df.empty else pd.Series([], dtype=bool)
    if mask.any():
        df.loc[mask, ["known_macro_f1", "unknown_f1",
                      "known_detect", "unknown_detect"]] = [
            known_macro_f1, unknown_f1, known_detect, unknown_detect
        ]
    else:
        df = pd.concat([df, pd.DataFrame([{
            "iteration": int(iteration),
            "known_macro_f1": float(known_macro_f1),
            "unknown_f1": float(unknown_f1),
            "known_detect": float(known_detect),
            "unknown_detect": float(unknown_detect)
        }])], ignore_index=True)

    df = df.sort_values("iteration").reset_index(drop=True)
    df.to_csv(log_path, index=False)
    print(f"[Iter {iteration}] Logged to {log_path}")



def evaluate_classifier(model, dataset, unknown_group, device='cpu', max_eval=10000, unknown_dataset=None,
                        var_threshold={}, confidence_threshold=0.5, energy_threshold={},
                        temperature=2.0, save_dir=None, timestamp=None,
                        iteration=None, log_f1=False):
    model.eval()
    unknown_class_idx = len(dataset.label_names)
    thresholds = {'top2': confidence_threshold, 'var': var_threshold, 'energy': energy_threshold}
    idx_known = np.random.choice(len(dataset), min(len(dataset), max_eval), replace=False)
    loader = DataLoader(Subset(dataset, idx_known), batch_size=128, shuffle=False)

    preds, labels = [], []
    # --- Known samples ---
    for x, y in loader:
        pred_batch, _ = apply_varmax_logic(
            model, x, device, temperature, thresholds, unknown_class_idx,
            return_logits=False, return_scores=False
        )
        preds.append(pred_batch)
        labels.append(y.numpy())

    preds = np.concatenate(preds) if preds else np.array([])
    labels = np.concatenate(labels) if labels else np.array([])

    # --- Unknown samples (optional) ---
    if unknown_dataset is not None:
        idx_unknown = np.random.choice(len(unknown_dataset), min(len(unknown_dataset), max_eval), replace=False)
        unknown_loader = DataLoader(Subset(unknown_dataset, idx_unknown), batch_size=128, shuffle=False)
        for x, _ in unknown_loader:
            pred_batch, _ = apply_varmax_logic(
                model, x, device, temperature, thresholds, unknown_class_idx,
                return_logits=False, return_scores=False
            )
            preds = np.concatenate([preds, pred_batch])
            labels = np.concatenate([labels, np.full(pred_batch.shape, unknown_class_idx)])

    # --- Metrics (no plots) ---
    known_mask = labels != unknown_class_idx
    print("Test Metrics (Known Classes Only):")
    acc_known = accuracy_score(labels[known_mask], preds[known_mask]) if known_mask.any() else 0.0
    prec_known = precision_score(labels[known_mask], preds[known_mask], average='macro', zero_division=0) if known_mask.any() else 0.0
    rec_known = recall_score(labels[known_mask], preds[known_mask], average='macro', zero_division=0) if known_mask.any() else 0.0
    known_macro_f1 = f1_score(labels[known_mask], preds[known_mask], average='macro', zero_division=0) if known_mask.any() else 0.0
    print(f"Acc={acc_known:.4f}, Prec={prec_known:.4f}, Rec={rec_known:.4f}, F1={known_macro_f1:.4f}")

    print("\nUnknown Detection Metrics:")
    true_unknown = (labels == unknown_class_idx)
    pred_unknown = (preds == unknown_class_idx)
    bin_true = true_unknown.astype(int)
    bin_pred = pred_unknown.astype(int)
    unknown_prec = precision_score(bin_true, bin_pred, zero_division=0)
    unknown_rec = recall_score(bin_true, bin_pred, zero_division=0)
    unknown_f1 = f1_score(bin_true, bin_pred, zero_division=0)
    print(f"Unknown Precision={unknown_prec:.4f}, Recall={unknown_rec:.4f}, F1={unknown_f1:.4f}")

    # ... after preds, labels are built ...

    known_mask   = (labels != unknown_class_idx)
    unknown_mask = (labels == unknown_class_idx)

    # --- Known detection accuracy (strict: must be correct class) ---
    if known_mask.any():
        known_detect = float((preds[known_mask] == labels[known_mask]).mean())
    else:
        known_detect = 0.0

    # (Optional) For visibility: how often known were at least accepted as "known"
    known_accept_rate = float((preds[known_mask] != unknown_class_idx).mean()) if known_mask.any() else 0.0

    # --- Unknown detection accuracy (equals unknown recall) ---
    if unknown_mask.any():
        unknown_detect = float((preds[unknown_mask] == unknown_class_idx).mean())
    else:
        unknown_detect = 0.0

    print("\nDetection (strict accuracies):")
    print(f"Known Detect Acc={known_detect*100:.2f}% | Unknown Detect Acc={unknown_detect*100:.2f}%")
    print(f"(debug) Known Accept Rate (not unknown)={known_accept_rate*100:.2f}%")

    # keep your existing F1 computations above as-is...
    if log_f1 and iteration is not None:
        log_iteration_f1(iteration,
                        known_macro_f1, unknown_f1,
                        known_detect, unknown_detect,
                        save_dir=save_dir)





def plot_mean_unknown_f1_hybrid(model_paths,
                                out_dir="StarLiteGAN/data/graphs",
                                out_name="mean_unknown_f1_hybrid.png",
                                sort_by_mean=False,
                                pad=0.05):
    """
    Plot mean Unknown F1 with ±1 std dev per model.
    Shows three horizontal lines (mean, mean±std) AND a vertical line linking mean±std.
    """
    import os, numpy as np, pandas as pd, matplotlib.pyplot as plt

    rows = []
    seen_dirs = set()
    for p in model_paths:
        d = p if os.path.isdir(p) else os.path.dirname(p)
        if not d or d in seen_dirs:
            continue
        seen_dirs.add(d)

        name = os.path.basename(os.path.normpath(d))
        csv = os.path.join(d, f"f1_score_log-{name}.csv")
        if not os.path.exists(csv):
            continue
        df = pd.read_csv(csv)
        if df.empty or "unknown_f1" not in df.columns:
            continue

        vals = df[df.get("iteration", 0) != -1]["unknown_f1"].dropna().values
        if len(vals) == 0:
            continue

        mean_val = float(vals.mean())
        std_val  = float(vals.std(ddof=0))

        # Clean up labels: remove "MAIN - Copy" and "MAIN"
        clean_name = (name.replace("MAIN - Copy", "")
                           .replace("MAIN", "")
                           .strip()
                           .replace("  ", " "))

        rows.append({"name": clean_name, "mean": mean_val, "std": std_val})

    if not rows:
        print("[plot_hybrid] nothing to plot")
        return

    if sort_by_mean:
        rows.sort(key=lambda r: r["mean"], reverse=True)

    labels = [r["name"] for r in rows]
    means  = [r["mean"] for r in rows]
    stds   = [r["std"] for r in rows]

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)

    # --- Plot ---
    plt.figure(figsize=(max(8, 1.3 * len(rows)), 6))
    x = np.arange(len(rows))

    for xi, m, s in zip(x, means, stds):
        # vertical line linking mean±std
        plt.plot([xi, xi], [m - s, m + s], color="black", linewidth=1.2)

        # mean (red horizontal line)
        plt.plot([xi - 0.25, xi + 0.25], [m, m], color="red", linewidth=2)
        # mean + std
        plt.plot([xi - 0.2, xi + 0.2], [m + s, m + s], color="black", linewidth=1.2)
        # mean - std
        plt.plot([xi - 0.2, xi + 0.2], [m - s, m - s], color="black", linewidth=1.2)

    plt.xticks(x, labels, rotation=18, ha="right")
    plt.ylabel("Unknown F1")
    plt.title("Mean Unknown F1 with ±1 Std Dev (per model)")

    # Dynamic y-limits with padding
    ymin = min(m - s for m, s in zip(means, stds))
    ymax = max(m + s for m, s in zip(means, stds))
    yrange = ymax - ymin
    plt.ylim(ymin - pad*yrange, ymax + pad*yrange)

    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[plot_hybrid] saved to {out_path}")



    



def compute_class_stats(model, dataset, device='cpu', temperature=1.0, max_eval=20000):
    model.eval()
    idx_subset = np.random.choice(len(dataset), min(len(dataset), max_eval), replace=False)
    loader = DataLoader(Subset(dataset, idx_subset), batch_size=128, shuffle=False)

    per_class_var, per_class_energy, per_class_top2 = {}, {}, {}

    for x, _ in loader:
        x = x.to(device)
        with torch.no_grad():
            logits = model(x).cpu().numpy()
            scaled = logits / temperature
            probs = torch.softmax(torch.tensor(scaled), dim=1).numpy()
            srt = np.sort(probs, axis=1)
            top2 = srt[:, -1] - srt[:, -2]

            abs_logits = np.abs(logits)
            var = np.var(abs_logits - abs_logits.mean(axis=1, keepdims=True), axis=1)
            energy = (temperature * torch.logsumexp(torch.tensor(scaled), dim=1)).numpy()

            pred_labels = np.argmax(logits, axis=1)
            for i, c in enumerate(pred_labels):
                c = int(c)
                per_class_var.setdefault(c, []).append(var[i])
                per_class_energy.setdefault(c, []).append(energy[i])
                per_class_top2.setdefault(c, []).append(top2[i])

    return per_class_var, per_class_energy, per_class_top2



if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    LOAD_MODEL_PATHS = [
        'StarLiteGAN/data/4ASK MAIN - Copy/4ASK-100.pt',
        'StarLiteGAN/data/16APSK MAIN - Copy/16APSK-100.pt',
        'StarLiteGAN/data/32PSK MAIN - Copy/32PSK-100.pt',
        'StarLiteGAN/data/64QAM MAIN - Copy/64QAM-100.pt',
        'StarLiteGAN/data/AM-DSB-WC MAIN - Copy/AM-DSB-WC-100.pt',
        'StarLiteGAN/data/AM-SSB-WC MAIN - Copy/AM-SSB-WC-100.pt',
        'StarLiteGAN/data/FM MAIN - Copy/FM-100.pt',
        'StarLiteGAN/data/GMSK MAIN - Copy/GMSK-100.pt',
        'StarLiteGAN/data/OQPSK MAIN - Copy/OQPSK-100.pt'

        



        #'StarLiteGAN/data/results/16-17_09-02-25/64QAM-1000.pt'
        #'StarLiteGAN/data/results/11-16_09-03-25/64QAM-200.pt'
        #'StarLiteGAN/data/results/05-10_09-02-25/64QAM-1000.pt'

        #'StarLiteGAN/data/results/15-33_08-30-25/16APSK-1000.pt',
        #'StarLiteGAN/data/results/02-26_08-31-25/32PSK-1000.pt',
        #'StarLiteGAN/data/results/14-31_08-31-25/AM-SSB-WC-1000.pt',
        #'StarLiteGAN/data/results/23-14_09-01-25/GMSK-1000.pt',
        #'StarLiteGAN/data/results/14-02_09-01-25/FM-1000.pt',
        #'StarLiteGAN/data/results/01-01_09-03-25/4ASK-1000.pt',
        #'StarLiteGAN/data/results/09-16_09-01-25/AM-DSB-WC-1000.pt',
        #'StarLiteGAN/data/results/18-39_09-01-25/OQPSK-1000.pt'
         
    ]
    new_thresholds = False  # load knobs from saved CSV 

    plot_mean_unknown_f1_hybrid(LOAD_MODEL_PATHS,
                                out_dir="StarLiteGAN/data/graphs",
                                out_name="mean_unknown_f1_hybrid.png",
                                sort_by_mean=False,
                                pad=0.05)



    for path in LOAD_MODEL_PATHS:
        filename = os.path.basename(path)
        parts = filename[:-3].split('-')
        unknown_group = '-'.join(parts[:-1])
        timestamp = parts[-1]

        snrs = [6, 8, 10, 12, 14, 16, 18, 20, 24, 26, 28, 30]
        mods = ['32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC','FM', 'OQPSK','GMSK','64QAM','4ASK']
        all_groups = ['32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC','FM', 'OQPSK','GMSK','64QAM','4ASK']

        train_groups = [g for g in all_groups if g != unknown_group]
        base_dataset = RadioMLDataset('StarLiteGAN/data/radioml_2018.hdf5', mods, snrs, normalize=False, split='test')
        grouped_train_ds = GroupedLabeledWrapper(base_dataset, selected_groups=train_groups)
        grouped_unknown_ds = GroupedLabeledWrapper(base_dataset, selected_groups=[unknown_group])

        model = ModulationClassifier(num_classes=len(grouped_train_ds.label_names))
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)

        # --- Class stats from known data (for percentile thresholds & baselines) ---
        base_vars, base_energy, base_top2 = compute_class_stats(model, grouped_train_ds, device=device)

        save_dir = os.path.dirname(path)
        csv_path = os.path.join(save_dir, f"thresholds-{timestamp}.csv")

        if new_thresholds:
            top2_threshold    = 0.87     # absolute gap
            var_percentiles   = [20, 80]
            energy_percentiles= [10, 90]
            pd.DataFrame([{
                "top2": top2_threshold,
                "var_lo": var_percentiles[0], "var_hi": var_percentiles[1],
                "energy_lo": energy_percentiles[0], "energy_hi": energy_percentiles[1]
            }]).to_csv(csv_path, index=False)
            print(f"Saved threshold knobs to {csv_path}")
        else:
            knobs = pd.read_csv(csv_path).iloc[0]
            top2_threshold    = float(knobs["top2"])
            var_percentiles   = [int(knobs["var_lo"]), int(knobs["var_hi"])]
            energy_percentiles= [int(knobs["energy_lo"]), int(knobs["energy_hi"])]
            print(f"Loaded threshold knobs from {csv_path}")

        class_ids = list(range(len(grouped_train_ds.label_names)))

        # --- Per-class banded thresholds for MAIN evaluator ---
        final_var_thresholds = {
            k: (float(np.percentile(base_vars[k], var_percentiles[0])),
                float(np.percentile(base_vars[k], var_percentiles[1])))
            for k in class_ids
        }
        if energy_percentiles and len(energy_percentiles) == 2:
            final_energy_thresholds = {
                k: (float(np.percentile(base_energy[k], energy_percentiles[0])),
                    float(np.percentile(base_energy[k], energy_percentiles[1])))
                for k in class_ids
            }
        else:
            final_energy_thresholds = {}

        # --- Single GLOBAL thresholds for baselines (UPPER bound only) ---
        all_var = np.concatenate([np.asarray(v) for v in base_vars.values()]) if base_vars else np.array([])
        if var_percentiles[1]==100:
            var_percentiles[1]-=10
        V_thr = float(np.percentile(all_var, var_percentiles[1])) if (all_var.size and len(var_percentiles) >= 2) else 0.0

        if energy_percentiles and len(energy_percentiles) >= 2:
            all_energy = np.concatenate([np.asarray(v) for v in base_energy.values()]) if base_energy else np.array([])
            if energy_percentiles[1]==100:
                energy_percentiles[1]-=10
            E_thr = float(np.percentile(all_energy, energy_percentiles[1])) if all_energy.size else None
        else:
            E_thr = None

        


        # reuse your absolute top-2 gap; feel free to override inside the loop
        t2_thr_global = float(top2_threshold)

        # ============ Run iterations ============
        for it in range(30):
            # MAIN
            evaluate_classifier(
                model,
                grouped_train_ds,
                unknown_group=unknown_group,
                device=device,
                unknown_dataset=grouped_unknown_ds,
                temperature=1.0,
                confidence_threshold=top2_threshold,
                var_threshold=final_var_thresholds,
                energy_threshold=final_energy_thresholds,
                save_dir=save_dir,
                timestamp=timestamp,
                iteration=it,
                max_eval=1000,
                log_f1=True
            )



        