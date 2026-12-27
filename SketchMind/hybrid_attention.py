import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from cnn import vision


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = vision()
        self.rnn = nn.GRU(5, 64, bidirectional=True, batch_first=True)
        self.score = nn.Sequential(
            nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1, bias=False)
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(256, 20))

    def forward(self, image, x, n):
        packed, _ = self.rnn(
            pack_padded_sequence(x, n, batch_first=True, enforce_sorted=False)
        )
        h, _ = pad_packed_sequence(packed, batch_first=True, total_length=x.size(1))
        mask = (
            torch.arange(x.size(1), device=x.device)[None, :] >= n.to(x.device)[:, None]
        )
        w = self.score(h).squeeze(-1).masked_fill(mask, -torch.inf).softmax(1)
        context = (h * w.unsqueeze(-1)).sum(1)
        return self.head(torch.cat((self.visual(image), context), 1)), w
