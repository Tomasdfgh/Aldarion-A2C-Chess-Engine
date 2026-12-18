import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

INPUT_PLANES = 119
POLICY_PLANES = 73


class ResidualBlock(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(x + self.bn2(self.conv2(y)))


class ChessNet(nn.Module):
    """
    AlphaZero style residual network.

    Returns (policy_logits, value): logits have shape (batch, 4672), laid out as
    (row, col, plane) to match board.move_to_index, and value is in [-1, 1] from
    the perspective of the side to move.
    """

    def __init__(self, blocks=10, filters=128):
        super().__init__()
        self.blocks = blocks
        self.filters = filters
        self.conv_in = nn.Conv2d(INPUT_PLANES, filters, 3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(filters)
        self.tower = nn.ModuleList(ResidualBlock(filters) for _ in range(blocks))

        # Convolutional policy head (as AlphaZero uses for chess): every logit is
        # computed at the square the piece moves from.
        self.policy_conv = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(filters)
        self.policy_out = nn.Conv2d(filters, POLICY_PLANES, 1)

        self.value_conv = nn.Conv2d(filters, 32, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 64, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x):
        x = F.relu(self.bn_in(self.conv_in(x)))
        for block in self.tower:
            x = block(x)

        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = self.policy_out(policy).permute(0, 2, 3, 1).flatten(1)

        value = F.relu(self.value_bn(self.value_conv(x))).flatten(1)
        value = torch.tanh(self.value_fc2(F.relu(self.value_fc1(value))))
        return policy, value

    def fuse_for_inference(self):
        """Fold batch norms into the convolutions. Inference only."""
        self.eval()

        def fuse(owner, conv, bn):
            setattr(owner, conv, fuse_conv_bn_eval(getattr(owner, conv), getattr(owner, bn)))
            setattr(owner, bn, nn.Identity())

        fuse(self, 'conv_in', 'bn_in')
        fuse(self, 'policy_conv', 'policy_bn')
        fuse(self, 'value_conv', 'value_bn')
        for block in self.tower:
            fuse(block, 'conv1', 'bn1')
            fuse(block, 'conv2', 'bn2')
        return self


def network_from_state_dict(state):
    """Build a ChessNet whose size matches a saved state dict."""
    blocks = len({k.split('.')[1] for k in state if k.startswith('tower.')})
    net = ChessNet(blocks=blocks, filters=state['conv_in.weight'].shape[0])
    net.load_state_dict(state)
    return net


def load_network(weight_path, device='cpu'):
    """Load weights from disk. Raises if the file is missing or unreadable."""
    state = torch.load(weight_path, map_location='cpu', weights_only=True)
    return network_from_state_dict(state).to(device)
