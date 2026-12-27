from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(5, 128, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 20))

    def forward(self, image, x, n):
        _, (h, c) = self.rnn(
            pack_padded_sequence(x, n, batch_first=True, enforce_sorted=False)
        )
        return self.head(h[-1]), None
