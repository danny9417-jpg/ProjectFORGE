"""Policy + value network for Connect Four.

Architecture is a small ResNet, in the spirit of AlphaZero but scaled to a
much simpler game:

    input (3, 6, 7)
        |
    3x3 conv → BN → ReLU             [stem, lifts to num_filters channels]
        |
    [residual block] x num_blocks    [trunk]
        |
        +→ policy head → 7 logits
        |
        +→ value head → scalar in [-1, +1]

Why ResNet? Residual connections let gradients flow cleanly through stacked
conv layers. For 6×7 we don't strictly *need* depth, but residual blocks are
the standard AlphaZero building block and they teach the right ideas. Four
blocks at 64 filters lands somewhere around 250–400K params — small enough
to train fast, big enough to actually learn.

Why no softmax in the policy head? We return raw logits because:
1. ``F.cross_entropy`` is more numerically stable when given logits + targets.
2. MCTS calls ``softmax`` separately when it needs a probability distribution
   over legal moves only (illegal moves get masked first).

Why ``tanh`` on the value head? AlphaZero models the value as the expected
game outcome from the current player's perspective: +1 win, -1 loss, 0 draw.
``tanh`` keeps the output in that range without us having to clamp it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# These match the geometry in core.game. Centralized here so a future
# experiment with a larger board only needs edits in two files.
BOARD_ROWS = 6
BOARD_COLS = 7
INPUT_CHANNELS = 3  # me / opponent / side-to-move plane


class ResidualBlock(nn.Module):
    """A standard pre-AlphaZero residual block.

    Conv → BN → ReLU → Conv → BN → (skip add) → ReLU. We use 3×3 convs with
    padding 1 so spatial dimensions are preserved — important because the
    input is already small (6×7) and we don't want to downsample.

    BatchNorm matters here: it stabilizes training even though our batch
    sizes are modest, and it's what every reference AlphaZero impl uses.
    The well-known "BN at inference with batch=1" issue is avoided because
    we always evaluate in ``eval()`` mode which uses running statistics.
    """

    def __init__(self, num_filters: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual  # skip connection
        return F.relu(out)


class ConnectFourNet(nn.Module):
    """Two-headed policy/value network."""

    def __init__(self, num_blocks: int = 4, num_filters: int = 64) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.num_filters = num_filters

        # ---- Stem: lift the 3-channel input to num_filters channels.
        self.stem_conv = nn.Conv2d(
            INPUT_CHANNELS, num_filters, kernel_size=3, padding=1, bias=False
        )
        self.stem_bn = nn.BatchNorm2d(num_filters)

        # ---- Trunk: a stack of identical residual blocks.
        self.trunk = nn.ModuleList(
            [ResidualBlock(num_filters) for _ in range(num_blocks)]
        )

        # ---- Policy head.
        # 1×1 conv squashes the channel dim to 2; this is the standard
        # "policy projection" choice from the AlphaZero paper. We then
        # flatten to (2 * 6 * 7) = 84 features and project to 7 column
        # logits. Returning logits (not softmax) is intentional — see
        # module docstring.
        self.policy_conv = nn.Conv2d(num_filters, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * BOARD_ROWS * BOARD_COLS, BOARD_COLS)

        # ---- Value head.
        # 1×1 conv to a single channel, then a small MLP (Linear→ReLU→Linear)
        # producing one scalar in [-1, +1].
        self.value_conv = nn.Conv2d(num_filters, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(BOARD_ROWS * BOARD_COLS, 64)
        self.value_fc2 = nn.Linear(64, 1)

        self._initialize_weights()

    # ------------------------------------------------------------------ init

    def _initialize_weights(self) -> None:
        """He-initialize convs and small-uniform-init linears.

        He init pairs naturally with ReLU; using PyTorch's default uniform
        Kaiming for convs is fine but being explicit here makes the
        intent obvious to a reader new to the framework.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=0, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------ forward

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the network.

        Args:
            x: ``(batch, 3, 6, 7)`` float tensor.

        Returns:
            Tuple of ``(policy_logits, value)`` where ``policy_logits`` has
            shape ``(batch, 7)`` and ``value`` has shape ``(batch, 1)``.
        """
        # Stem
        h = F.relu(self.stem_bn(self.stem_conv(x)))

        # Trunk
        for block in self.trunk:
            h = block(h)

        # Policy head
        p = F.relu(self.policy_bn(self.policy_conv(h)))
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        # Value head
        v = F.relu(self.value_bn(self.value_conv(h)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value

    # ------------------------------------------------------------------ utility

    def count_parameters(self) -> int:
        """Total number of trainable parameters. Useful for the train log."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
