import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import os
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
from datetime import datetime
from prepData import RadioMLDataset, GroupedLabeledWrapper

class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim, device='cpu'):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim).to(device))

    def forward(self, features, labels):
        batch_size = features.size(0)
        centers_batch = self.centers.index_select(0, labels)
        return nn.functional.mse_loss(features, centers_batch)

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
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x, return_features=False):
        features = [self.branches[i](x[:, i:i+1, :]) for i in range(8)]
        fused = torch.cat(features, dim=1)
        features = self.feature_layer(fused)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits

    def extract_features(self, x):
        features = [self.branches[i](x[:, i:i+1, :]) for i in range(8)]
        return torch.cat(features, dim=1)

def train_classifier(model, dataset, device='cuda', epochs=20, batch_size=64, batches_per_epoch=300, unknown_group=None):
    timestamp = datetime.now().strftime("%H-%M_%m-%d-%y")
    save_dir = f"StarLiteGAN/data/results/{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    num_classes = len(dataset.label_names)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
    center_loss = CenterLoss(num_classes=num_classes, feat_dim=256, device=device)
    optimizer = optim.Adam(list(model.parameters()) + list(center_loss.parameters()), lr=1e-3)

    # --- Minimal LR decay: cosine annealing over epochs ---
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    model.to(device)
    epoch_losses = []

    lambda_center = 0.1  # adjust weighting for center loss

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        loader_iter = iter(train_loader)
        all_preds = []
        all_labels = []
        bar = tqdm(total=batches_per_epoch, desc=f"Epoch {epoch}/{epochs}", unit='batch')

        for batch_idx in range(batches_per_epoch):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                x, y = next(loader_iter)
            x, y = x.to(device), y.to(device)
            logits, features = model(x, return_features=True)
            loss = ce_loss(logits, y) + lambda_center * center_loss(features, y)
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

        avg_loss = total_loss / (batches_per_epoch * batch_size)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch}/{epochs} - Avg Loss: {avg_loss:.4f}")

        # step the scheduler once per epoch
        scheduler.step()

    unknown_group = unknown_group.replace('/', '-')
    model_filename = f"{unknown_group}-{epochs}.pt"
    model_path = os.path.join(save_dir, model_filename)

    torch.save(model.state_dict(), model_path)
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, epochs + 1), epoch_losses, marker='o')
    plt.title('Training Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.tight_layout()
    loss_plot_path = os.path.join(save_dir, f"LOT-{timestamp}.png")
    plt.savefig(loss_plot_path)
    plt.close()
    print(f"LOT Graph saved to {loss_plot_path}")
    return save_dir, timestamp



if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    snrs = [6,8,10,12,14,16,18,20,22,24,26, 28, 30]
    mods = ['32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC','64APSK', 'OQPSK','128QAM','64QAM','4ASK']
    all_groups = ['32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC','64APSK', 'OQPSK','128QAM','64QAM','4ASK']
    #['32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC','64APSK', 'OQPSK','128QAM','64QAM','4ASK'] Alt group
    #['32PSK', '16APSK','AM-SSB-WC','AM-DSB-WC','FM', 'OQPSK','GMSK','64QAM','4ASK'] normal group
    groups = ['64QAM']
    for i in groups:
        unknown_group = i 
        train_groups = [g for g in all_groups if g != unknown_group]
        base_dataset = RadioMLDataset('StarLiteGAN/data/radioml_2018.hdf5', mods, snrs, normalize=False,split='train')
        grouped_train_ds = GroupedLabeledWrapper(base_dataset, selected_groups=train_groups)
        grouped_unknown_ds = GroupedLabeledWrapper(base_dataset, selected_groups=[unknown_group]) 
        model = ModulationClassifier(num_classes=len(grouped_train_ds.label_names))
        train_classifier(model, grouped_train_ds, device, epochs=1000, batch_size=64, batches_per_epoch=200, unknown_group=unknown_group)