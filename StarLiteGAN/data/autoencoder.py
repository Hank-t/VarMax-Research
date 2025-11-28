import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from sklearn.decomposition import PCA
import numpy as np
from matplotlib.patches import Patch
from prepData import RadioMLDataset

class Conv1dAutoencoder(nn.Module):
    def __init__(self):
        super(Conv1dAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(6, 16, kernel_size=3, stride=2, padding=1),  # (16, 512)
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1), # (32, 256)
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1), # (64, 128)
            nn.ReLU()
        )
        self.bottleneck = nn.Sequential(
            nn.Conv1d(64, 24, kernel_size=3, stride=1, padding=1), # (24, 128)
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(24, 64, kernel_size=4, stride=2, padding=1),  # (64, 256)
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),  # (32, 512)
            nn.ReLU(),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),  # (16, 1024)
            nn.ReLU(),
            nn.Conv1d(16, 6, kernel_size=3, padding=1)  # final output (6, 1024)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        latent = self.bottleneck(encoded)
        decoded = self.decoder(latent)
        return decoded

def train_autoencoder(model, train_dataset, test_dataset=None, epochs=30, batch_size=32, lr=5e-4, device='cuda'):
    model = model.to(device)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_set, val_set = random_split(train_dataset, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    mse = nn.MSELoss()
    l1 = nn.L1Loss()
    criterion = lambda x, y: 0.5 * mse(x, y) + 0.5 * l1(x, y)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for data in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Training]'):
            inputs = data.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
        scheduler.step()
        epoch_loss = running_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                inputs = data.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, inputs)
                val_loss += loss.item() * inputs.size(0)
        val_epoch_loss = val_loss / len(val_loader.dataset)

        print(f'Epoch {epoch+1}/{epochs}')
        print(f'  - Avg Training Loss: {epoch_loss:.6f}')
        print(f'  - Avg Validation Loss: {val_epoch_loss:.6f}')
        torch.save(model.state_dict(), f"checkpoints/autoencoder_epoch_{epoch+1}.pt")

    if test_dataset:
        print("\n[INFO] Computing Reconstruction Loss Distributions...")
        model.eval()
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
        test_losses = []
        with torch.no_grad():
            for sample in test_loader:
                sample = sample.to(device)
                recon = model(sample)
                loss = criterion(recon, sample).item()
                test_losses.append(loss)

        train_losses = []
        train_loader_full = DataLoader(train_dataset, batch_size=1, shuffle=False)
        with torch.no_grad():
            for sample in train_loader_full:
                sample = sample.to(device)
                recon = model(sample)
                loss = criterion(recon, sample).item()
                train_losses.append(loss)

        plt.figure(figsize=(8, 5))
        plt.hist(train_losses, bins=100, color='blue', alpha=0.5, edgecolor='black', label='Train')
        plt.hist(test_losses, bins=100, color='red', alpha=0.5, edgecolor='black', label='Test')
        plt.title("Reconstruction Loss Distribution")
        plt.xlabel("Reconstruction Loss")
        plt.ylabel("Count")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        print("\n[INFO] Plotting Train vs Test Signal Samples...")
        fig, axs = plt.subplots(6, 2, figsize=(12, 12))
        train_loader_vis = DataLoader(train_dataset, batch_size=1, shuffle=False)
        test_loader_vis = DataLoader(test_dataset, batch_size=1, shuffle=False)
        train_sample = next(iter(train_loader_vis))[0].numpy()
        test_sample = next(iter(test_loader_vis))[0].numpy()
        for ch in range(6):
            axs[ch, 0].plot(train_sample[ch], label=f'Train Ch {ch+1}')
            axs[ch, 1].plot(test_sample[ch], label=f'Test Ch {ch+1}')
            axs[ch, 0].legend()
            axs[ch, 1].legend()
        axs[0, 0].set_title('Train Sample')
        axs[0, 1].set_title('Test Sample')
        plt.tight_layout()
        plt.show()
if __name__ == "__main__":

    selected_mods = ['16QAM', '32QAM', '64QAM', '128QAM', '256QAM']
    selected_snrs = [6,8,10,12,14,16,18,20,22,24,26,28,30]

    closed_dataset = RadioMLDataset('data/radioml_2018.hdf5', selected_mods ,selected_snrs ,normalize=False)
    test_dataset, train_dataset = closed_dataset.split_even_odd()
    

    model = Conv1dAutoencoder()
    train_autoencoder(model, train_dataset=train_dataset, test_dataset=test_dataset, epochs=30, batch_size=32)
