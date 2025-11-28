# bit_miner_step2.py — normalize 256-dim features, then per-class means
import os, json, numpy as np

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    X, y = d["X"].astype(np.float32), d["y"].astype(int)
    class_names = d["label_names"] if "label_names" in d else np.array(sorted(np.unique(y)))
    if X.shape[0] != len(y): raise ValueError("X and y length mismatch.")
    return X, y, np.array(class_names)

def zscore_features(X, eps=1e-6):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return (X - mu) / (sd + eps), mu.squeeze(0), sd.squeeze(0)

def per_class_mean_std(X, y):
    classes = np.array(sorted(np.unique(y)))
    C, U = len(classes), X.shape[1]
    means = np.zeros((C, U), np.float32)
    stds  = np.zeros((C, U), np.float32)
    for i, c in enumerate(classes):
        idx = (y == c)
        if not idx.any():  # keep row; fill zeros if class absent (shouldn't happen)
            continue
        Xi = X[idx]
        means[i] = Xi.mean(0)
        stds[i]  = Xi.std(0)
    return classes, means, stds

def save_outputs(base_path, classes, class_names,
                 raw_means, raw_stds, norm_means, norm_stds, mu, sd):
    out_dir = os.path.dirname(base_path)
    np.savez(os.path.join(out_dir, "neuron_class_stats_normalized.npz"),
             classes=classes, class_names=class_names,
             mean_act_raw=raw_means, std_act_raw=raw_stds,
             mean_act_norm=norm_means, std_act_norm=norm_stds,
             feat_mu=mu, feat_sd=sd)

    # Compact JSON preview: per neuron, list all class mean (normalized) values
    preview = []
    for u in range(norm_means.shape[1]):
        preview.append({
            "neuron": int(u),
            "classes": [
                {"class": str(c), "mean_norm": float(norm_means[i, u])}
                for i, c in enumerate(classes)
            ]
        })
    with open(os.path.join(out_dir, "neuron_class_stats_normalized.json"), "w") as f:
        json.dump(preview, f, indent=2)

def main():
    npz_path = "StarLiteGAN/data/results/05-10_09-02-25/features_dump.npz"

    X, y, class_names = load_npz(npz_path)
    print(f"Loaded N={X.shape[0]} U={X.shape[1]} C={len(np.unique(y))}")

    # Raw per-class means (for reference)
    classes, raw_means, raw_stds = per_class_mean_std(X, y)

    # Z-score across the whole dataset (feature-wise), then per-class means on normalized features
    Xn, mu, sd = zscore_features(X)
    _, norm_means, norm_stds = per_class_mean_std(Xn, y)

    # Save both raw and normalized stats
    save_outputs(npz_path, classes, class_names, raw_means, raw_stds, norm_means, norm_stds, mu, sd)

    # Quick sanity prints
    print("Raw means range:    ", float(raw_means.min()), "→", float(raw_means.max()))
    print("Norm means range:   ", float(norm_means.min()), "→", float(norm_means.max()))
    print("Saved: neuron_class_stats_normalized.(npz/json)")

if __name__ == "__main__":
    main()
