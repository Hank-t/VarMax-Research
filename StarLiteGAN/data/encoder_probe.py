import numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score

from prepData import RadioMLDataset, GroupedLabeledWrapper
from discriminate import ModulationClassifier  # ← set this

@torch.no_grad()
def extract_feats(model, loader, device):
    model.eval()
    X, y = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        _, feats = model(xb, return_features=True)  # 256-d
        X.append(feats.cpu().numpy()); y.append(yb.numpy())
    return np.concatenate(X), np.concatenate(y)

def lin_probe(Xtr, ytr, Xte, yte):
    sc = StandardScaler(); Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
    clf = LogisticRegression(max_iter=2000, n_jobs=-1); clf.fit(Xtr, ytr)
    return accuracy_score(yte, clf.predict(Xte))

def knn1(Xtr, ytr, Xte, yte):
    sc = StandardScaler(); Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
    knn = KNeighborsClassifier(n_neighbors=1); knn.fit(Xtr, ytr)
    return accuracy_score(yte, knn.predict(Xte))

def head_acc_on_loader(model, loader, device):
    model.eval()
    n, correct = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            logits = model(xb)  # no return_features
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            n += yb.numel()
    return correct / max(1, n)



def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    DATA = 'StarLiteGAN/data/radioml_2018.hdf5'
    snrs = list(range(6, 32, 2))
    mods = ['32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC','64APSK', 'OQPSK','128QAM','64QAM','4ASK']

    unknown = '64QAM'  # ← set to your held-out
    known = [m for m in mods if m != unknown]

    base = RadioMLDataset(DATA, selected_mods=mods, selected_snrs=snrs, normalize=False, split='test')
    ds = GroupedLabeledWrapper(base, selected_groups=known)
    #loader = DataLoader(ds, batch_size=256, shuffle=False)
    # right after building the loader
    subset_size = 20000  # or smaller, e.g., 10000
    indices = np.random.choice(len(ds), subset_size, replace=False)
    subset = torch.utils.data.Subset(ds, indices)
    loader = DataLoader(subset, batch_size=256, shuffle=False)


    model = ModulationClassifier(num_classes=len(ds.label_names)).to(device)
    state = torch.load('StarLiteGAN/data/results/05-10_09-02-25/64QAM-1000.pt', map_location=device)  # ← set path
    model.load_state_dict(state, strict=True)
    X, y = extract_feats(model, loader, device)

    (tr, te), = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42).split(X, y)
    acc_lp  = lin_probe(X[tr], y[tr], X[te], y[te])
    acc_knn = knn1(X[tr], y[tr], X[te], y[te])

    print(f"linear-probe: {acc_lp*100:.2f}%")
    print(f"1-NN:         {acc_knn*100:.2f}%")

    head_acc = head_acc_on_loader(model, loader, device)
    print(f"classifier-head: {head_acc*100:.2f}%")

if __name__ == "__main__":
    main()
