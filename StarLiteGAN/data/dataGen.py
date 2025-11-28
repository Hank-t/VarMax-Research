import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.fft import fft
from scipy.fftpack import dct
import pywt


def iq_to_polar(iq):
    """
    Converts IQ data to polar coordinates.
    Input shape: (2, N), where iq[0] = I, iq[1] = Q
    Output shape: (2, N), where [0] = r, [1] = theta
    """
    I = iq[0]
    Q = iq[1]
    r = np.sqrt(I**2 + Q**2)
    theta = np.arctan2(Q, I)
    return np.stack([r, theta], axis=0).astype(np.float32)


class RadioMLDataset(Dataset):
    def __init__(self, h5_file, selected_mods, selected_snrs, normalize=True):
        self.file_path = h5_file
        self.file = h5py.File(h5_file, 'r')
        self.data = self.file['X']
        self.labels = self.file['Y']
        self.SNR = self.file['Z']
        self.normalize = normalize

        self.modulations = [
            'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK',
            '16PSK', '32PSK', '16APSK', '32APSK', '64APSK', '128APSK',
            '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
            'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
            'FM', 'GMSK', 'OQPSK'
        ]
        self.snrs = list(range(-20, 32, 2))

        counter = 0
        self.index_map = {}
        for mod in self.modulations:
            self.index_map[mod] = {}
            for snr in self.snrs:
                self.index_map[mod][snr] = range(counter, counter + 4096)
                counter += 4096

        self.indices = [
            i for mod in selected_mods
                for snr in selected_snrs
                for i in self.index_map[mod][snr]
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        raw = self.data[self.indices[idx]]
        iq  = raw.T.astype(np.float32)  # (2, 1024)

        # Time-domain data
        xt = iq.copy()

        # Frequency-domain data
        complex_signal = iq[0] + 1j * iq[1]
        Xf = fft(complex_signal)
        xf = np.stack([Xf.real, Xf.imag], axis=0).astype(np.float32)

        # DCT-domain data
        xc0 = dct(iq[0], type=2, norm='ortho')
        xc1 = dct(iq[1], type=2, norm='ortho')
        xc = np.stack([xc0, xc1], axis=0).astype(np.float32)

        # Wavelet Transform (Haar)
        coeffs_real = pywt.wavedec(iq[0], 'haar', level=2)
        coeffs_imag = pywt.wavedec(iq[1], 'haar', level=2)
        wavelet_real = np.concatenate(coeffs_real)
        wavelet_imag = np.concatenate(coeffs_imag)
        wavelet = np.stack([wavelet_real, wavelet_imag], axis=0).astype(np.float32)

        # Constellation map as 2D histogram
        H, xedges, yedges = np.histogram2d(iq[0], iq[1], bins=32, range=[[-1,1],[-1,1]])
        constellation = H[np.newaxis, :, :].astype(np.float32)

        # Polar coordinates
        polar = iq_to_polar(iq)  # (2, 1024)

        if self.normalize:
            xt = np.tanh(xt)
            xf = np.tanh(xf)
            xc = np.tanh(xc)
            wavelet = np.tanh(wavelet)
            constellation = constellation / np.max(constellation + 1e-6)
            polar[0] = polar[0] / (np.max(polar[0]) + 1e-6)
            polar[1] = polar[1] / np.pi  # normalize to [-1, 1]

        return (
            torch.from_numpy(xt),
            torch.from_numpy(xf),
            torch.from_numpy(xc),
            torch.from_numpy(wavelet),
            torch.from_numpy(constellation),
            torch.from_numpy(polar)
        )
