# bit_miner.py  (step 1: dump encoder features)
import os, numpy as np, torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from prepData import RadioMLDataset, GroupedLabeledWrapper
from discriminate import ModulationClassifier   # <-- fix this import

@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    feats, labels = [], []
    for xb, yb in tqdm(loader, desc="extracting features"):
        xb = xb.to(device)
        _, f = model(xb, return_features=True)
        feats.append(f.cpu().numpy())
        labels.append(yb.numpy())
    X = np.concatenate(feats)
    y = np.concatenate(labels)
    return X, y

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # --- same configuration as your probe ---
    snrs = [6,8,10,12,14,16,18,20,22,24,26,28,30]
    all_groups = ['32PSK','16APSK','AM-SSB-WC','AM-DSB-WC',
                  'GMSK','OQPSK','FM','64QAM','4ASK']
    unknown_group = '64QAM'
    known_groups = [g for g in all_groups if g != unknown_group]

    DATA_PATH = 'StarLiteGAN/data/radioml_2018.hdf5'
    WEIGHTS_PATH = 'StarLiteGAN/data/results/05-10_09-02-25/64QAM-1000.pt'  # <-- fill in
    model_dir = os.path.dirname(WEIGHTS_PATH)
    OUT_PATH = os.path.join(model_dir, "features_dump.npz")

    # --- dataset ---
    base = RadioMLDataset(DATA_PATH, selected_mods=all_groups,
                          selected_snrs=snrs, normalize=False, split='train')
    ds = GroupedLabeledWrapper(base, selected_groups=known_groups)

    # subsample for speed if you want
    subset_size = 200000
    idx = np.random.choice(len(ds), subset_size, replace=False)
    subset = torch.utils.data.Subset(ds, idx)
    loader = DataLoader(subset, batch_size=256, shuffle=False)

    # --- model ---
    model = ModulationClassifier(num_classes=len(known_groups)).to(device)
    state = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    # --- extract + save ---
    X, y = extract_features(model, loader, device)
    np.savez(OUT_PATH, X=X, y=y, label_names=np.array(ds.label_names))
    print(f"saved {X.shape[0]} samples, {X.shape[1]}-dim features to {OUT_PATH}")

if __name__ == "__main__":
    main()
