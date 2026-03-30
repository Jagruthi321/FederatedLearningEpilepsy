'''import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGNet(nn.Module):
    def __init__(self, n_channels=23, n_samples=1280):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=(1, 64),
            padding=(0, 32),
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(16)

        self.depthwise = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=(n_channels, 1),
            groups=16,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(32)

        self.pool1 = nn.AvgPool2d((1, 4))
        self.dropout = nn.Dropout(0.5)

        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=32,
            kernel_size=(1, 16),
            padding=(0, 8),
            bias=False
        )
        self.bn3 = nn.BatchNorm2d(32)
        self.pool2 = nn.AvgPool2d((1, 8))

        # compute feature size dynamically
        with torch.no_grad():
            x = torch.zeros(1, 1, n_channels, n_samples)
            x = self._forward_features(x)
            self.feature_dim = x.shape[1]

        self.classifier = nn.Linear(self.feature_dim, 1)

    def _forward_features(self, x):
        x = F.elu(self.bn1(self.conv1(x)))
        x = F.elu(self.bn2(self.depthwise(x)))
        x = self.pool1(x)
        x = self.dropout(x)
        x = F.elu(self.bn3(self.conv2(x)))
        x = self.pool2(x)
        x = x.flatten(1)
        return x

    def forward(self, x):
        x = self._forward_features(x)
        x = self.classifier(x)
        return x.squeeze(1)'''
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=(1, 64), padding=(0, 32))
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=(23, 1))
        self.bn2 = nn.BatchNorm2d(32)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # classifier will be created dynamically
        self.classifier = nn.Linear(32, 1)

    def forward(self, x):
        x = F.elu(self.bn1(self.conv1(x)))
        x = F.elu(self.bn2(self.conv2(x)))

        x = self.pool(x)        # (B, 32, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 32)

        x = self.classifier(x)
        return x.squeeze()


class CausalConv1d(nn.Module):
    """
    1D convolution with causal padding (only pads on the left).
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, bias: bool = True):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad only on the left to preserve causality.
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

        self.downsample = None
        if in_channels != out_channels:
            # Residual connection to match channels
            self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x if self.downsample is None else self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.dropout(out)

        return F.relu(out + res)


class TemporalConvNet(nn.Module):
    """
    Stack of dilated causal temporal convolution blocks.
    Input:  (B, C, T)
    Output: (B, C_out, T)
    """

    def __init__(
        self,
        in_channels: int,
        num_channels: list[int],
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        layers = []
        dilation = 1
        prev_channels = in_channels
        for out_channels in num_channels:
            layers.append(
                TemporalBlock(
                    in_channels=prev_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            prev_channels = out_channels
            dilation *= 2
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TemporalAttention(nn.Module):
    """
    Temporal attention pooling:
      - computes attention weights over time steps
      - returns a context vector as weighted sum of hidden states
    """

    def __init__(self, feature_dim: int):
        super().__init__()
        self.score_conv = nn.Conv1d(feature_dim, 1, kernel_size=1, bias=False)

    def forward(self, h: torch.Tensor):
        # h: (B, F, T)
        scores = self.score_conv(h)  # (B, 1, T)
        attn_weights = torch.softmax(scores.squeeze(1), dim=-1)  # (B, T)

        # Weighted sum across time
        context = (h * attn_weights.unsqueeze(1)).sum(dim=-1)  # (B, F)
        return context, attn_weights


class TCNWithAttention(nn.Module):
    def __init__(
        self,
        in_channels: int = 23,
        num_channels: list[int] | None = None,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        if num_channels is None:
            num_channels = [64, 64, 64]

        self.tcn = TemporalConvNet(
            in_channels=in_channels,
            num_channels=num_channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.feature_dim = num_channels[-1]
        self.attn = TemporalAttention(feature_dim=self.feature_dim)
        self.classifier = nn.Linear(self.feature_dim, 1)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x: (B, C, T)
        h = self.tcn(x)  # (B, F, T)
        context, attn_weights = self.attn(h)  # (B, F), (B, T)
        logits = self.classifier(context).squeeze(-1)  # (B,)

        if return_attention:
            return logits, attn_weights
        return logits

