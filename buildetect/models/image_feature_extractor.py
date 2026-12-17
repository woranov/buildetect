from os import PathLike
from typing import Literal, Self, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def add_mask_input(conv: nn.Conv2d) -> nn.Conv2d:
    """Extend an RGB stem while preserving its predictions at initialization."""
    extended = nn.Conv2d(
        4,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        extended.weight[:, :3].copy_(conv.weight)
        extended.weight[:, 3].zero_()
        if extended.bias is not None and conv.bias is not None:
            extended.bias.copy_(conv.bias)
    return extended


def load_moco_encoder_weights():
    """Load MoCo encoder weights from Zenodo.

    Returns:
        dict: State dictionary with MoCo encoder weights
    """
    url = "https://zenodo.org/record/7379715/files/moco_tp.pth.tar?download=1"
    ckpt = torch.hub.load_state_dict_from_url(url, map_location="cpu")
    state_dict = ckpt["state_dict"]

    new_state = {}

    for k, v in state_dict.items():
        if k.startswith("module.encoder_q.") and not k.startswith(
            "module.encoder_q.fc"
        ):
            new_key = k.removeprefix("module.encoder_q.")
            new_state[new_key] = v

    return new_state


class ImageSequenceModelConfig(TypedDict):
    reverse_chronological_order: bool
    pretrained_cnn: Literal["resnet18", "resnet34", "resnet50", "custom"]
    pretrained_cnn_weights: Literal["DEFAULT", "MOCO"] | str | None
    input_channels: Literal[3, 4]
    cnn_trainable_layers: int
    dropout: float
    lstm_hidden_dim: int
    lstm_layers: int
    lstm_bidirectional: bool
    lstm_type: Literal["LSTM", "GRU"]
    use_image_age: bool


class SimpleFeatureCNN(nn.Module):
    def __init__(self, input_channels: int = 3, output_dim=128):
        super().__init__()

        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.maxpool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool2d(3)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(128, output_dim)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.maxpool1(x)

        x = F.relu(self.conv2(x))
        x = self.maxpool2(x)

        x = F.relu(self.conv3(x))
        x = self.global_pool(x)  # [B, 128, 1, 1]

        x = x.view(x.size(0), -1)  # [B, 128]

        features = self.fc(x)  # [B, output_dim]
        return features


class ImageFeatureExtractor(nn.Module):
    def __init__(
        self,
        reverse_chronological_order: bool = True,
        pretrained_cnn: Literal[
            "resnet18", "resnet34", "resnet50", "custom"
        ] = "resnet18",
        pretrained_cnn_weights: Literal["DEFAULT", "MOCO"] | str | None = "DEFAULT",
        cnn_trainable_layers: int = 2,
        input_channels: Literal[3, 4] = 4,
        dropout: float = 0.3,
        lstm_hidden_dim: int = 512,
        lstm_layers: int = 1,
        lstm_bidirectional: bool = True,
        lstm_type: Literal["LSTM", "GRU"] = "LSTM",
        use_image_age: bool = False,
    ):
        super().__init__()

        self.config: ImageSequenceModelConfig = {
            "reverse_chronological_order": reverse_chronological_order,
            "pretrained_cnn": pretrained_cnn,
            "pretrained_cnn_weights": pretrained_cnn_weights,
            "input_channels": input_channels,
            "cnn_trainable_layers": cnn_trainable_layers,
            "dropout": dropout,
            "lstm_hidden_dim": lstm_hidden_dim,
            "lstm_layers": lstm_layers,
            "lstm_bidirectional": lstm_bidirectional,
            "lstm_type": lstm_type,
            "use_image_age": use_image_age,
        }

        self.reverse_chronological_order = reverse_chronological_order

        if pretrained_cnn == "resnet18":
            if pretrained_cnn_weights == "MOCO":
                raise ValueError("MOCO only supported for resnet50")

            weights = models.ResNet18_Weights[pretrained_cnn_weights] if pretrained_cnn_weights else None
            cnn = models.resnet18(weights=weights)
            self.cnn_output_dim = cnn.fc.in_features  # 512 for ResNet18
        elif pretrained_cnn == "resnet34":
            if pretrained_cnn_weights == "MOCO":
                raise ValueError("MOCO only supported for resnet50")

            weights = models.ResNet34_Weights[pretrained_cnn_weights] if pretrained_cnn_weights else None
            cnn = models.resnet34(weights=weights)
            self.cnn_output_dim = cnn.fc.in_features
        elif pretrained_cnn == "resnet50":
            if pretrained_cnn_weights and pretrained_cnn_weights != "MOCO":
                weights = models.ResNet50_Weights[pretrained_cnn_weights]
                cnn = models.resnet50(weights=weights)
            else:
                cnn = models.resnet50(weights=None)

            self.cnn_output_dim = cnn.fc.in_features  # 2048 for ResNet50

        elif pretrained_cnn == "custom":
            if pretrained_cnn_weights not in (None, "DEFAULT"):
                raise ValueError("Custom CNN does not support pretrained weights")

            cnn = SimpleFeatureCNN(input_channels=input_channels)
            self.cnn_output_dim = cnn.fc.out_features  # 256 for SimpleFeatureCNN

        else:
            raise NotImplementedError(f"{pretrained_cnn!r} not supported")

        if pretrained_cnn_weights == "MOCO":
            moco_weights = load_moco_encoder_weights()
            missing_keys, unexpected_keys = cnn.load_state_dict(
                moco_weights, strict=False
            )
            assert all(k.startswith("fc") for k in missing_keys), (
                f"unexpected missing keys {missing_keys}"
            )
            assert not unexpected_keys, (
                f"expected no unexpected keys, but got: {unexpected_keys}"
            )

        if pretrained_cnn != "custom":
            cnn.fc = nn.Identity()  # type: ignore

            if input_channels == 4:
                cnn.conv1 = add_mask_input(cnn.conv1)

        self.cnn = cnn

        target_params = self.cnn.parameters()
        for param in target_params:
            param.requires_grad = False

        for module in self.cnn.modules():
            if isinstance(module, nn.BatchNorm1d | nn.BatchNorm2d):
                # batchnorm layers should continue training while parameters stay frozen
                module.train()

        if cnn_trainable_layers < 0:  # handle -1
            cnn_trainable_layers = len(list(self.cnn.children()))

        if cnn_trainable_layers:
            all_children = list(self.cnn.children())
            # remove avgpool and fc (last 2)
            feature_layers = all_children[:-2]
            target_params = feature_layers[-cnn_trainable_layers:]

            for layer in target_params:
                for param in layer.parameters():
                    param.requires_grad = True

            if input_channels == 4:
                self.cnn.conv1.requires_grad_(True)

        self.age_emb = nn.Linear(1, 32)
        self.use_image_age = use_image_age
        lstm_input_dim = self.cnn_output_dim + (self.age_emb.out_features if use_image_age else 0)

        self.lstm_output_dim = (
            lstm_hidden_dim * 2 if lstm_bidirectional else lstm_hidden_dim
        )

        if lstm_type == "GRU":
            self.lstm = nn.GRU(
                input_size=lstm_input_dim,
                hidden_size=lstm_hidden_dim,
                num_layers=lstm_layers,
                batch_first=True,  # expects (batch, seq, feature)
                bidirectional=lstm_bidirectional,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )
        else:
            self.lstm = nn.LSTM(
                input_size=lstm_input_dim,
                hidden_size=lstm_hidden_dim,
                num_layers=lstm_layers,
                batch_first=True,  # expects (batch, seq, feature)
                bidirectional=lstm_bidirectional,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )

    def forward(
        self,
        img_batch: torch.Tensor,
        img_age_batch: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, C, H, W = img_batch.shape

        # reshape to (batch_size * seq_len, C, H, W) to process all images in the batch
        cnn_in = img_batch.view(batch_size * seq_len, C, H, W)
        cnn_out_features = self.cnn(cnn_in)
        cnn_out_flat = torch.flatten(cnn_out_features, 1)

        lstm_in = cnn_out_flat.view(batch_size, seq_len, self.cnn_output_dim)
        if self.use_image_age:
            age_features = self.age_emb(img_age_batch.unsqueeze(-1))
            lstm_in = torch.cat((lstm_in, age_features), dim=-1)

        if self.reverse_chronological_order:
            positions = torch.arange(seq_len, device=img_batch.device)
            valid_lengths = lengths.to(img_batch.device).unsqueeze(1)
            reverse_index = torch.where(
                positions < valid_lengths, valid_lengths - 1 - positions, positions
            )
            lstm_in = lstm_in.gather(1, reverse_index.unsqueeze(-1).expand_as(lstm_in))

        lengths_cpu = lengths.cpu()

        packed_input = pack_padded_sequence(
            lstm_in,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,  # allow unsorted lengths
        )

        packed_output, h = self.lstm(packed_input)

        h_n = h[0] if isinstance(self.lstm, nn.LSTM) else h

        # unpack the sequences back to padded format
        lstm_out, output_lengths = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=seq_len,
        )

        if self.reverse_chronological_order:
            lstm_out = lstm_out.gather(1, reverse_index.unsqueeze(-1).expand_as(lstm_out))

        return lstm_out, h_n

    def save(self, save_path: PathLike[str]) -> None:
        torch.save(
            {
                "state_dict": self.state_dict(),
                "config": self.config,
            },
            save_path,
        )

    @classmethod
    def from_saved(
        cls, save_path: PathLike[str], map_location: str | torch.device | None = None
    ) -> Self:
        checkpoint = torch.load(save_path, map_location=map_location)

        model = cls(
            dropout=0,  # old default for compatibility
            **checkpoint["config"],
        )
        model.load_state_dict(checkpoint["state_dict"])
        return model
