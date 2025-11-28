import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.fft import fft
from scipy.fftpack import dct

class RadioMLDataset(Dataset):
    def __init__(self, h5_file, selected_mods, selected_snrs, normalize=True):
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

        self.index_map = {}
        counter = 0
        for mod in self.modulations:
            self.index_map[mod] = {}
            for snr in self.snrs:
                self.index_map[mod][snr] = range(counter, counter + 4096)
                counter += 4096

        self.indices = [
            i
            for mod in selected_mods
            for snr in selected_snrs
            for i in self.index_map[mod][snr]
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        raw = self.data[self.indices[idx]]
        iq = raw.T.astype(np.float32)

        xt = iq
        complex_signal = iq[0] + 1j * iq[1]
        Xf = fft(complex_signal)
        xf = np.stack([Xf.real, Xf.imag], axis=0).astype(np.float32)

        xc0 = dct(iq[0], type=2, norm='ortho')
        xc1 = dct(iq[1], type=2, norm='ortho')
        xc = np.stack([xc0, xc1], axis=0).astype(np.float32)

        magnitude = np.abs(complex_signal)
        phase = np.angle(complex_signal)
        polar = np.stack([magnitude, phase], axis=0).astype(np.float32)

        if self.normalize:
            xt = np.tanh(xt)
            xf = np.tanh(xf)
            xc = np.tanh(xc)
            polar[0] = np.tanh(polar[0])
            polar[1] = np.sin(polar[1])

        combined = np.vstack((xt, xf, xc, polar))
        return torch.from_numpy(combined)

class GroupedLabeledWrapper(Dataset):
    def __init__(self, base_dataset, selected_groups=None):
        self.base = base_dataset

        full_mod_list = [
            'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK',
            '16PSK', '32PSK', '16APSK', '32APSK', '64APSK', '128APSK',
            '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
            'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
            'FM', 'GMSK', 'OQPSK'
        ]

        modulation_to_group = {
            #'OOK': 'Amplitude-Digital',  '8ASK': 'Amplitude-Digital',
            '4ASK': '4ASK',
            # 'AM-SSB-SC': 'Amplitude-SSB',  'AM-DSB-SC': 'Amplitude-DSB',
            'AM-DSB-WC': 'AM-DSB-WC',
            'AM-SSB-WC': 'AM-SSB-WC',
             #'BPSK': 'Phase-Basic', 'QPSK': 'Phase-Basic',
            'GMSK':'GMSK',
            'OQPSK': 'OQPSK',
             #'8PSK': 'Phase-High', '16PSK': 'Phase-High', 
            '32PSK': '32PSK',
             #'16QAM': 'QAM', '32QAM': 'QAM', '128QAM': 'QAM', '256QAM': 'QAM',
             '64QAM': '64QAM',
             # '32APSK': 'APSK', '64APSK': 'APSK', '128APSK': 'APSK',
             '16APSK': '16APSK',
             'FM': 'FM'
        }

        groups = sorted(list(set(modulation_to_group.values())))
        self.group_to_idx = {group: i for i, group in enumerate(groups)}
        self.label_names = groups

        if selected_groups is not None:
            # Restrict to only selected groups
            self.label_names = [g for g in self.label_names if g in selected_groups]
            self.group_to_idx = {group: i for i, group in enumerate(self.label_names)}

        self.valid_indices = []
        self.mapped_labels = []

        for i in range(len(self.base.indices)):
            global_idx = self.base.indices[i]
            mod_idx = np.argmax(self.base.labels[global_idx])
            mod_name = full_mod_list[mod_idx]
            group_name = modulation_to_group[mod_name]

            if selected_groups is None or group_name in self.group_to_idx:
                self.valid_indices.append(i)
                self.mapped_labels.append(self.group_to_idx[group_name])

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        base_idx = self.valid_indices[idx]
        x = self.base[base_idx]
        tensor8 = torch.stack([x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]])
        return tensor8, torch.tensor(self.mapped_labels[idx], dtype=torch.long)