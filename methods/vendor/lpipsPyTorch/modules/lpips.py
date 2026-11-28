import torch
import torch.nn as nn

from .networks import LinLayers, get_network
from .utils import get_state_dict


class LPIPS(nn.Module):
    def __init__(self, net_type: str = "alex", version: str = "0.1"):
        if version != "0.1":
            raise ValueError("only LPIPS v0.1 is supported")
        super().__init__()
        self.net = get_network(net_type)
        self.lin = LinLayers(self.net.n_channels_list)
        self.lin.load_state_dict(get_state_dict(net_type, version))

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        feat_x, feat_y = self.net(x), self.net(y)
        diff = [(fx - fy) ** 2 for fx, fy in zip(feat_x, feat_y)]
        result = [layer(value).mean((2, 3), True) for value, layer in zip(diff, self.lin)]
        return torch.sum(torch.cat(result, 0), 0, True)
