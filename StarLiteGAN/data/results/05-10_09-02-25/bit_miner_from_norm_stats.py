# build_binary_codebook_greedy.py
import numpy as np
import os
import json

# ------------------------------------------------------------
# Load feature dump (from bit_miner.py)
# ------------------------------------------------------------
def load_features(path):
    d = np.load(path, allow_pickle=True)
    X = d["X"].astype(np.float32)   # [N, D]
    y = d["y"].astype(int)          # [N]
    label_names = d["label_names"]  # [C]
    return X, y, label_names


# ------------------------------------------------------------
# Compute class centroids from extracted features
# ------------------------------------------------------------
def compute_class_centroids(X, y, C):
    D = X.shape[1]
    M = np.zeros((C, D), np.float32)
    counts = np.zeros(C, np.int32)

    for xi, yi in zip(X, y):
        M[yi] += xi
        counts[yi] += 1

    for c in range(C):
        if counts[c] > 0:
            M[c] /= counts[c]

    return M   # [C, D]


# ------------------------------------------------------------
# Convert each neuron (feature dim) to a binary bit over classes
# ------------------------------------------------------------
def binarize_neurons(M):
    C, D = M.shape
    bits = np.zeros((C, D), np.int8)

    for j in range(D):
        col = M[:, j]
        thr = np.median(col)
        bits[:, j] = (col > thr).astype(np.int8)

    return bits  # [C, D], each col is bit pattern across classes


# ------------------------------------------------------------
# Hamming distance utilities
# ------------------------------------------------------------
def min_pairwise_hamming(codes):
    """
    codes: [C, K] binary matrix
    returns:
        min_dist, avg_dist
    """
    C, K = codes.shape
    if K == 0:
        return 0.0, 0.0

    min_d = np.inf
    sum_d = 0.0
    cnt = 0

    for i in range(C):
        for j in range(i + 1, C):
            d = np.sum(codes[i] != codes[j])
            if d < min_d:
                min_d = d
            sum_d += d
            cnt += 1

    avg_d = sum_d / max(1, cnt)
    return float(min_d), float(avg_d)


# ------------------------------------------------------------
# Greedy selection of neurons to maximize codeword distances
# ------------------------------------------------------------
def select_neurons_greedy(bit_cols, K=40):
    """
    bit_cols: [C, D] binary matrix (each column is a candidate neuron)
    K: number of neurons/bits to select

    Returns:
        codebook: [C, K] binary matrix
        selected_indices: list of length K with chosen neuron indices
    """
    C, D = bit_cols.shape

    # start empty
    selected = []
    codebook = np.zeros((C, 0), dtype=np.int8)

    for k in range(K):
        best_j = None
        best_min = -1.0
        best_avg = -1.0

        for j in range(D):
            if j in selected:
                continue

            candidate = bit_cols[:, j:j+1]  # [C, 1]
            new_codes = np.concatenate([codebook, candidate], axis=1)  # [C, current+1]

            min_d, avg_d = min_pairwise_hamming(new_codes)

            # First maximize min distance, then avg distance as tiebreaker
            if min_d > best_min or (min_d == best_min and avg_d > best_avg):
                best_min = min_d
                best_avg = avg_d
                best_j = j

        if best_j is None:
            # no improvement possible; break early
            print(f"Stopped at {k} bits; no further improvement.")
            break

        # accept best_j
        selected.append(best_j)
        codebook = np.concatenate([codebook, bit_cols[:, best_j:best_j+1]], axis=1)

        print(f"Selected neuron {best_j} as bit {k}, "
              f"min Hamming so far = {best_min}, avg = {best_avg}")

    return codebook.astype(np.float32), selected


# ------------------------------------------------------------
# Save in ECOC format compatible with your training
# ------------------------------------------------------------
def save_codebook(out_dir, label_names, codebook, selected_indices):
    out_npz = os.path.join(out_dir, "neuron_codebook_norm.npz")
    out_json = os.path.join(out_dir, "selected_neurons_norm.json")

    np.savez(
        out_npz,
        classes=np.arange(len(label_names)),
        class_names=np.array(label_names),
        codebook=codebook.astype(np.float32),
        svd_dims=np.array([0], np.int32),   # legacy field
        min_l2=np.array([0], np.float32),   # unused here
    )

    meta = {
        "K": int(codebook.shape[1]),
        "binary": True,
        "selected_neuron_indices": [int(i) for i in selected_indices],
    }

    with open(out_json, "w") as f:
        json.dump(meta, f, indent=2)

    return out_npz, out_json


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    FEATURES_PATH = "StarLiteGAN/data/results/05-10_09-02-25/features_dump.npz"
    TARGET_BITS = 40

    X, y, label_names = load_features(FEATURES_PATH)
    C = len(label_names)

    print(f"Loaded features: X={X.shape}, C={C}")

    # 1) centroids
    M = compute_class_centroids(X, y, C)
    print("Built centroid matrix:", M.shape)

    # 2) binarize each neuron to a bit over classes
    bit_cols = binarize_neurons(M)   # [C, D]
    print("Binarized neurons -> bits:", bit_cols.shape)

    # 3) greedy selection of neurons to maximize codeword distances
    codebook, selected = select_neurons_greedy(bit_cols, K=TARGET_BITS)
    print("Final codebook shape:", codebook.shape)
    print("Selected neuron indices:", selected)

    # 4) save
    out_dir = os.path.dirname(FEATURES_PATH)
    npz, js = save_codebook(out_dir, label_names, codebook, selected)
    print("Saved:", npz)
    print("Saved:", js)


if __name__ == "__main__":
    main()
