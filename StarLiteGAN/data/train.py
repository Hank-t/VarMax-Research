import torch
import matplotlib.pyplot as plt
from prepData import RadioMLDataset
from autoencoder import Conv1dAutoencoder

# Load dataset and model
dataset = RadioMLDataset('data/radioml_2018.hdf5', range(150000, 170000, 10), normalize=False)
sample = dataset[1900].unsqueeze(0)  # Add batch dimension

model = Conv1dAutoencoder()
model.load_state_dict(torch.load("data/autoencoder_epoch_30.pt"))
model.eval()

# Run inference
with torch.no_grad():
    reconstructed = model(sample).squeeze(0).numpy()
    original = sample.squeeze(0).numpy()
    diff = original - reconstructed

# Plot
fig, axs = plt.subplots(3, 1, figsize=(12, 10))

axs[0].set_title("Original Signal")
for ch in range(6):
    axs[0].plot(original[ch], label=f"Ch {ch+1}")
axs[0].legend()

axs[1].set_title("Reconstructed Signal")
for ch in range(6):
    axs[1].plot(reconstructed[ch], label=f"Ch {ch+1}")
axs[1].legend()

axs[2].set_title("Difference (Original - Reconstructed)")
for ch in range(6):
    axs[2].plot(diff[ch], label=f"Ch {ch+1}")
axs[2].legend()

plt.tight_layout()
plt.show()