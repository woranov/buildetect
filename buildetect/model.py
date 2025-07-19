from os import PathLike
from pathlib import Path
from typing import Literal, Self, TypedDict

import torch
import torch.nn as nn
import torchvision.models as models


def load_moco_encoder_weights():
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
    pretrained_cnn: Literal["resnet18", "resnet50"]
    pretrained_cnn_weights: Literal["DEFAULT", "MOCO"] | str
    cnn_trainable_layers: int
    dropout: float
    lstm_hidden_dim: int
    lstm_layers: int
    lstm_bidirectional: bool


class ImageSequenceFeatures(nn.Module):
    def __init__(
        self,
        reverse_chronological_order: bool = True,
        pretrained_cnn: Literal["resnet18", "resnet50"] = "resnet18",
        pretrained_cnn_weights: Literal["DEFAULT", "MOCO"] | str = "DEFAULT",
        cnn_trainable_layers: int = 0,
        dropout: float = 0.3,
        lstm_hidden_dim: int = 512,
        lstm_layers: int = 1,
        lstm_bidirectional: bool = True,
    ):
        super().__init__()

        self.config: ImageSequenceModelConfig = {
            "reverse_chronological_order": reverse_chronological_order,
            "pretrained_cnn": pretrained_cnn,
            "pretrained_cnn_weights": pretrained_cnn_weights,
            "cnn_trainable_layers": cnn_trainable_layers,
            "dropout": dropout,
            "lstm_hidden_dim": lstm_hidden_dim,
            "lstm_layers": lstm_layers,
            "lstm_bidirectional": lstm_bidirectional,
        }

        self.reverse_chronological_order = reverse_chronological_order

        if pretrained_cnn == "resnet18":
            if pretrained_cnn_weights == "MOCO":
                raise ValueError("MOCO only supported for resnet50")

            weights = models.ResNet18_Weights[pretrained_cnn_weights]
            cnn = models.resnet18(weights=weights)
            self.cnn_output_dim = cnn.fc.in_features  # 512 for ResNet18
        elif pretrained_cnn == "resnet50":
            if pretrained_cnn_weights != "MOCO":
                weights = models.ResNet50_Weights[pretrained_cnn_weights]
                cnn = models.resnet50(weights=weights)
            else:
                cnn = models.resnet50(weights=None)

            self.cnn_output_dim = cnn.fc.in_features  # 2048 for ResNet50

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

        # Remove the final classification layer
        self.cnn_features = nn.Sequential(*list(cnn.children())[:-1])

        target_params = self.cnn_features.parameters()
        for param in target_params:
            param.requires_grad = False

        for module in self.cnn_features.modules():
            if isinstance(module, nn.BatchNorm1d | nn.BatchNorm2d):
                # batchnorm layers should continue training while parameters stay frozen
                module.train()

        if cnn_trainable_layers < 0:  # handle -1
            cnn_trainable_layers = len(list(self.cnn_features.children()))

        if cnn_trainable_layers:
            # unfreeze the last `cnn_trainable_layers` blocks
            target_params = list(self.cnn_features.children())[-cnn_trainable_layers:]
            for layer in target_params:
                for param in layer.parameters():
                    param.requires_grad = True

        self.lstm_output_dim = (
            lstm_hidden_dim * 2 if lstm_bidirectional else lstm_hidden_dim
        )

        self.lstm = nn.LSTM(
            input_size=self.cnn_output_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,  # expects (batch, seq, feature)
            bidirectional=lstm_bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

    def forward(self, img_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.reverse_chronological_order:
            # start with most recent image
            img_batch = torch.flip(img_batch, dims=[1])

        batch_size, seq_len, C, H, W = img_batch.shape

        # reshape to (batch_size * seq_len, C, H, W) to process all images in the batch
        cnn_in = img_batch.view(batch_size * seq_len, C, H, W)
        cnn_out_features = self.cnn_features(cnn_in)
        cnn_out_flat = torch.flatten(cnn_out_features, 1)

        lstm_in = cnn_out_flat.view(batch_size, seq_len, self.cnn_output_dim)

        # TODO: pack_padded_sequence for better performance with variable-length sequences

        # lstm_out: (batch_size, seq_len, lstm_hidden_dim)
        lstm_out, (_, lstm_hidden) = self.lstm(lstm_in)

        if self.reverse_chronological_order:
            lstm_out = torch.flip(lstm_out, dims=[1])

        return lstm_out, lstm_hidden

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
        model.load_state_dict(checkpoint["state_dict"], strict=False)
        return model


class ImageSequenceClassifier(nn.Module):
    def __init__(self, feature_model: ImageSequenceFeatures):
        super().__init__()
        self.config = {}
        self.feature_model = feature_model
        self.dropout = nn.Dropout(feature_model.config["dropout"])
        self.classifier = nn.Linear(self.feature_model.lstm_output_dim, 1)

    def forward(self, img_batch: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.feature_model(img_batch)

        out = self.dropout(lstm_out)
        logits = self.classifier(out)

        return logits

    def save(self, save_path: PathLike[str]) -> None:
        save_path = Path(save_path)
        feature_model_save_path = save_path.with_suffix(".feature_model.pth")
        self.feature_model.save(feature_model_save_path)

        torch.save(
            {
                "state_dict": self.state_dict(),
                "config": self.config,
            },
            save_path,
        )

    @classmethod
    def from_saved(
        cls,
        save_path: PathLike[str],
        feature_model: ImageSequenceFeatures | None = None,
        map_location: str | torch.device | None = None,
    ) -> Self:
        checkpoint = torch.load(save_path, map_location=map_location)

        if feature_model is None:
            feature_model = ImageSequenceFeatures.from_saved(save_path)

        model = cls(feature_model=feature_model)
        model.load_state_dict(checkpoint["state_dict"], strict=False)
        return model


class BuildingMetaModelConfig(TypedDict):
    input_dim: int
    output_dim: int
    hidden_dim: int
    dropout: float


class BuildingMetaModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.config: BuildingMetaModelConfig = {
            "input_dim": input_dim,
            "output_dim": output_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
        }

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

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

        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model


class FusionModel(nn.Module):
    def __init__(
        self,
        img_feature_model: ImageSequenceFeatures,
        meta_model: BuildingMetaModel,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.config = {
            "dropout": dropout,
            "hidden_dim": hidden_dim,
        }

        self.img_feature_model = img_feature_model
        self.meta_model = meta_model
        self.dropout = nn.Dropout(dropout)

        self.regression_head = nn.Sequential(
            nn.Linear(
                img_feature_model.lstm_output_dim + meta_model.output_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, img_batch: torch.Tensor, meta_features: torch.Tensor
    ) -> torch.Tensor:
        _, lstm_last_hidden = self.img_feature_model(img_batch)
        meta_out = self.meta_model(meta_features)

        combined = torch.cat((lstm_last_hidden, meta_out), dim=-1)
        combined = self.dropout(combined)

        out = self.regression_head(combined)

        return out
