import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


class CNN1D_Tuned(nn.Module):
    def __init__(self, seq_len, num_classes):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=7, padding=3)
        self.bn1   = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(2)
        self.drop1 = nn.Dropout(0.2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)
        self.drop2 = nn.Dropout(0.3)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm1d(128)
        self.pool3 = nn.MaxPool1d(2)
        self.drop3 = nn.Dropout(0.4)

        conv_out_len = seq_len // 8
        self.fc1 = nn.Linear(128 * conv_out_len, 128)
        self.drop_fc = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.drop1(self.pool1(F.relu(self.bn1(self.conv1(x)))))
        x = self.drop2(self.pool2(F.relu(self.bn2(self.conv2(x)))))
        x = self.drop3(self.pool3(F.relu(self.bn3(self.conv3(x)))))
        x = x.view(x.size(0), -1)
        x = self.drop_fc(F.relu(self.fc1(x)))
        return self.fc2(x)

class CNN1D_Simple(nn.Module):
    def __init__(self, seq_len, num_classes):
        super().__init__()
        self.conv = nn.Conv1d(1, 16, kernel_size=7, padding=3)
        self.pool = nn.MaxPool1d(2)
        conv_out = seq_len // 2
        self.fc = nn.Linear(16 * conv_out, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)
    
class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = F.relu(out)
        return out


class ResNet1D(nn.Module):
    """
    Simple ResNet-like model for 1D signals.
    Input: (B, 1, seq_len)
    """

    def __init__(self, seq_len, num_classes, layers=(2, 2, 2, 2), base_channels=16):
        super().__init__()
        self.in_channels = base_channels

        self.conv1 = nn.Conv1d(1, base_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # ResNet stages
        self.layer1 = self._make_layer(base_channels,  layers[0], stride=1)
        self.layer2 = self._make_layer(base_channels*2, layers[1], stride=2)
        self.layer3 = self._make_layer(base_channels*4, layers[2], stride=2)
        self.layer4 = self._make_layer(base_channels*8, layers[3], stride=2)

        # Global average pooling over time
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(base_channels*8, num_classes)


    def _make_layer(self, out_channels, blocks, stride):
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock1D(self.in_channels, out_channels, stride=s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, 1, L)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.global_pool(x)   # (B, C, 1)
        x = x.squeeze(-1)         # (B, C)
        x = self.dropout(x)
        x = self.fc(x)

        return x
class InceptionBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_sizes=(9, 19, 39), bottleneck_channels=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)

        convs = []
        for k in kernel_sizes:
            convs.append(
                nn.Conv1d(bottleneck_channels, out_channels, kernel_size=k,
                          padding=k // 2, bias=False)
            )
        self.convs = nn.ModuleList(convs)

        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

        self.bn = nn.BatchNorm1d(out_channels * (len(kernel_sizes) + 1))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: (B, C, L)
        bottleneck = self.bottleneck(x)

        outs = []
        for conv in self.convs:
            outs.append(conv(bottleneck))

        pool = self.maxpool(x)
        pool = self.conv_pool(pool)
        outs.append(pool)

        x = torch.cat(outs, dim=1)
        x = self.bn(x)
        x = self.relu(x)
        return x


class InceptionTime(nn.Module):  # Very Slow Algorithm
    """
    InceptionTime-style model for 1D signals.
    """

    def __init__(self, seq_len, num_classes,
                 num_blocks=6,
                 in_channels=1,
                 out_channels=32,
                 bottleneck_channels=32):
        super().__init__()

        blocks = []
        channels = in_channels
        for _ in range(num_blocks):
            block = InceptionBlock1D(
                in_channels=channels,
                out_channels=out_channels,
                bottleneck_channels=bottleneck_channels,
            )
            blocks.append(block)
            channels = out_channels * 4  # 3 kernels + pool path

        self.inception_blocks = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x):
        # x: (B, 1, L)
        x = self.inception_blocks(x)   # (B, C, L')
        x = self.global_pool(x)        # (B, C, 1)
        x = x.squeeze(-1)              # (B, C)
        x = self.fc(x)
        return x
class CNN_LSTM(nn.Module):
    """
    CNN front-end + LSTM back-end.
    Input: (B, 1, seq_len)
    """

    def __init__(self, seq_len, num_classes,
                 conv_channels=32,
                 lstm_hidden=64,
                 lstm_layers=1,
                 bidirectional=False):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(1, conv_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # L -> L/2
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # L/2 -> L/4
        )

        self.bidirectional = bidirectional
        lstm_input_dim = conv_channels
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        fc_in_dim = lstm_hidden * (2 if bidirectional else 1)
        self.fc = nn.Linear(fc_in_dim, num_classes)

    def forward(self, x):
        # x: (B, 1, L)
        x = self.conv(x)               # (B, C, L')
        x = x.permute(0, 2, 1)         # (B, L', C) for LSTM (batch_first)
        out, (h_n, c_n) = self.lstm(x)

        if self.bidirectional:
            # Concatenate last forward and last backward hidden states
            h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, 2*hidden)
        else:
            h_last = h_n[-1]                               # (B, hidden)

        logits = self.fc(h_last)
        return logits

class TimeSeriesTransformer(nn.Module):
    """
    Transformer encoder for 1D time series.
    Input: (B, 1, seq_len)
    """

    def __init__(self, seq_len, num_classes,
                 d_model=64,
                 nhead=4,
                 num_layers=2,
                 dim_feedforward=128,
                 dropout=0.1):
        super().__init__()

        self.d_model = d_model

        # Project scalar channel → d_model
        self.input_proj = nn.Conv1d(1, d_model, kernel_size=1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,   # easier: (B, L, E)
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (B, 1, L)
        B, C, L = x.shape

        # project to d_model
        x = self.input_proj(x)      # (B, d_model, L)
        x = x.permute(0, 2, 1)      # (B, L, d_model)

        # trim / pad positional embedding if seq_len differs
        if self.pos_embed.size(1) != L:
            if self.pos_embed.size(1) > L:
                pos = self.pos_embed[:, :L, :]
            else:
                # if shorter, interpolate
                pos = F.interpolate(
                    self.pos_embed.permute(0, 2, 1),
                    size=L,
                    mode="linear",
                    align_corners=False,
                ).permute(0, 2, 1)
        else:
            pos = self.pos_embed

        x = x + pos  # (B, L, d_model)

        x = self.transformer_encoder(x)  # (B, L, d_model)

        # global average pooling over time
        x = x.permute(0, 2, 1)      # (B, d_model, L)
        x = self.global_pool(x)     # (B, d_model, 1)
        x = x.squeeze(-1)           # (B, d_model)
        x = self.fc(x)              # (B, num_classes)
        return x
    
    
# TCN building blocks + model
class Chomp1d(nn.Module):
    """Trim the right side after padding so output length == input length."""
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size]


class TemporalBlock(nn.Module):
    """
    Residual block with two dilated causal Conv1d layers:
      (Conv1d -> Chomp -> ReLU -> Dropout) x 2 + residual
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        # causal padding on the left only: padding = (kernel_size-1)*dilation
        pad = (kernel_size - 1) * dilation

        self.conv1 = weight_norm(nn.Conv1d(in_channels, out_channels,
                                           kernel_size, padding=pad, dilation=dilation))
        self.chomp1 = Chomp1d(pad)
        self.relu1 = nn.ReLU(inplace=True)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(out_channels, out_channels,
                                           kernel_size, padding=pad, dilation=dilation))
        self.chomp2 = Chomp1d(pad)
        self.relu2 = nn.ReLU(inplace=True)
        self.drop2 = nn.Dropout(dropout)

        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1)

        self.final_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.relu1(out)
        out = self.drop1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.relu2(out)
        out = self.drop2(out)

        res = x if self.downsample is None else self.downsample(x)
        return self.final_relu(out + res)


class TemporalConvNet(nn.Module):
    """
    Stack of TemporalBlocks with exponentially increasing dilation:
    dilations = 1, 2, 4, ... for each level.
    channels: list like [32, 32, 64, 64] (len == num_levels)
    """
    def __init__(self, in_channels, channels, kernel_size=3, dropout=0.2):
        super().__init__()
        levels = []
        for i in range(len(channels)):
            dilation = 2 ** i
            in_ch = in_channels if i == 0 else channels[i-1]
            out_ch = channels[i]
            levels.append(
                TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout)
            )
        self.network = nn.Sequential(*levels)

    def forward(self, x):
        return self.network(x)


class TCN(nn.Module):
    """
    Temporal Convolutional Network for 1D signals.
    Input: (B, 1, L)
    Defaults: 4 levels, kernel_size=5, dropout=0.2
    """
    def __init__(self, seq_len, num_classes,
                 channels=(32, 32, 64, 64),
                 kernel_size=5,
                 dropout=0.2,
                 use_last_timestep=True):
        super().__init__()
        self.use_last_timestep = use_last_timestep

        self.tcn = TemporalConvNet(
            in_channels=1,
            channels=list(channels),
            kernel_size=kernel_size,
            dropout=dropout
        )

        # Two pooling strategies:
        # - use_last_timestep=True: causal TCN typical (take last time step)
        # - else: global average pool over time (robust if seq_len varies)
        out_channels = channels[-1]
        if use_last_timestep:
            self.classifier = nn.Linear(out_channels, num_classes)
        else:
            self.gap = nn.AdaptiveAvgPool1d(1)
            self.classifier = nn.Linear(out_channels, num_classes)

    def forward(self, x):
        # x: (B, 1, L)
        y = self.tcn(x)  # (B, C, L) with same temporal length as input
        if self.use_last_timestep:
            # take last timestep (causal)
            y = y[:, :, -1]          # (B, C)
        else:
            # global average pool over time
            y = self.gap(y).squeeze(-1)  # (B, C)
        logits = self.classifier(y)  # (B, num_classes)
        return logits

# Registry: map names → classes
MODEL_REGISTRY = {
    "cnn_tuned": CNN1D_Tuned,
    "cnn_simple": CNN1D_Simple,
    # add:
    "resnet1d": ResNet1D,
    "inceptiontime": InceptionTime,
    "cnn_lstm": CNN_LSTM,
    "ts_transformer": TimeSeriesTransformer,
    "tcn": TCN,
}


def create_model(name, seq_len, num_classes):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}")
    return MODEL_REGISTRY[name](seq_len, num_classes)
