import torch
import torch.nn as nn

from .image_feature_extractor import ImageFeatureExtractor
from .metadata_mlp import MetadataMLP


def extract_final_lstm_output(lstm: nn.LSTM, h_n: torch.Tensor) -> torch.Tensor:
    num_directions = 2 if lstm.bidirectional else 1
    start = (lstm.num_layers - 1) * num_directions
    end = start + num_directions
    final_layer = h_n[start:end]  # (D, B, H)
    return final_layer.transpose(0, 1).reshape(h_n.shape[1], -1)  # (B, D * H)


class FusionRegressor(nn.Module):
    def __init__(
        self,
        img_feature_model: ImageFeatureExtractor,
        meta_model: MetadataMLP,
        hidden_dims: list[int] = [128, 64],
        dropout: float = 0.3,
    ):
        super().__init__()

        self.img_feature_model = img_feature_model
        self.meta_model = meta_model

        layers: list[nn.Module] = []

        def add_layer(layer_cls: type[nn.Linear], *, out_features: int, **kwargs):
            layers.extend(
                [
                    layer_cls(out_features=out_features, **kwargs),
                    nn.LayerNorm(out_features),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )

        for i, hidden_dim in enumerate(hidden_dims):
            if i == 0:
                add_layer(nn.LazyLinear, out_features=hidden_dim)
            else:
                add_layer(
                    nn.Linear,
                    in_features=hidden_dims[i - 1],
                    out_features=hidden_dim,
                )

        layers.append(nn.Linear(in_features=hidden_dims[-1], out_features=1))

        self.dropout = nn.Dropout(dropout)
        self.fusion_network = nn.Sequential(*layers)

    def forward(
        self,
        img_batch: torch.Tensor,
        img_age_batch: torch.Tensor,
        lengths: torch.Tensor,
        meta_features: torch.Tensor,
    ) -> torch.Tensor:
        _, h_n = self.img_feature_model(img_batch, img_age_batch, lengths)
        meta_out = self.meta_model(meta_features)

        combined = torch.cat(
            (extract_final_lstm_output(self.img_feature_model.lstm, h_n), meta_out),
            dim=-1,
        )
        combined = self.dropout(combined)

        out = self.fusion_network(combined)

        return out
