import torch
import torch.nn as nn
import torch.nn.functional as F

# 33 product families × 54 stores = 1782 series
NUM_SERIES = 33 * 54
OUTPUT_DAYS = 16


class TCNModel(nn.Module):
    """
    Temporal Convolutional Network for multi-step sales forecasting.
    Dilated convolutions capture long-range dependencies without deep stacking.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(NUM_SERIES, 64, kernel_size=3, padding=2,  dilation=1)
        self.conv2 = nn.Conv1d(64,         64, kernel_size=3, padding=4,  dilation=2)
        self.conv3 = nn.Conv1d(64,         64, kernel_size=3, padding=8,  dilation=4)
        self.fc    = nn.Linear(64, NUM_SERIES * OUTPUT_DAYS)

    def forward(self, x):
        # x: (batch, seq_len, num_series) → transpose for Conv1d
        x = x.transpose(1, 2)
        x = F.relu(self.conv1(x)[:, :, :-2])   # trim padding
        x = F.relu(self.conv2(x)[:, :, :-4])
        x = F.relu(self.conv3(x)[:, :, :-8])
        # take last time step → reshape to (batch, output_days, num_series)
        return self.fc(x[:, :, -1]).view(-1, OUTPUT_DAYS, NUM_SERIES)
