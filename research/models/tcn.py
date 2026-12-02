"""Original causal TCN architecture and training hyperparameters."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from sklearn.preprocessing import StandardScaler

class Block(nn.Module):
    def __init__(self, inputs, width, dilation):
        super().__init__()
        self.left = 2 * dilation
        self.layers = nn.ModuleList([
            weight_norm(nn.Conv1d(n, width, 3, dilation=dilation)) for n in [inputs, width]
        ])
        self.dropout = nn.Dropout(0.1)
        self.skip = nn.Conv1d(inputs, width, 1) if inputs != width else nn.Identity()

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = self.dropout(F.relu(layer(F.pad(h, (self.left, 0)))))
        return F.relu(self.skip(x) + h)


class RiskTCN(nn.Module):
    def __init__(self, channels=2):
        super().__init__()
        # Two causal length-3 convolutions per block: receptive field 125 sessions.
        self.blocks = nn.Sequential(*(Block(channels if i == 0 else 4, 4, dilation)
                                      for i, dilation in enumerate((1, 2, 4, 8, 16))))
        self.head = nn.Linear(6, 1)

    def forward(self, seq, macro):
        price = self.blocks(seq.transpose(1, 2))[:, :, -1]
        return self.head(torch.cat([price, macro], dim=1)).squeeze(1)


def _fit_tcn_with_train(seq, macro, y, train, test, epochs=12):
    torch.manual_seed(42)
    seq_tr, seq_te = seq[train], seq[test]
    s = StandardScaler().fit(seq_tr.reshape(-1, seq_tr.shape[-1]))
    x_tr = torch.tensor((seq_tr - s.mean_) / s.scale_, dtype=torch.float32)
    x_te = torch.tensor((seq_te - s.mean_) / s.scale_, dtype=torch.float32)

    ms = StandardScaler().fit(macro[train])
    m_tr = torch.tensor(ms.transform(macro[train]), dtype=torch.float32)
    m_te = torch.tensor(ms.transform(macro[test]), dtype=torch.float32)
    y_tr = torch.tensor(y[train], dtype=torch.float32)

    net = RiskTCN(seq_tr.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    n_tr = len(train)
    for _ in range(epochs):
        for batch in torch.randperm(n_tr).split(64):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(
                net(x_tr[batch], m_tr[batch]), y_tr[batch]
            ).backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        return net(x_tr, m_tr).sigmoid().numpy(), net(x_te, m_te).sigmoid().numpy()
