import torch
import torch.nn as nn


class MetadataMLP(nn.Module):
    def __init__(
        self,
        output_dim: int = 64,
        hidden_dims: list[int] = [128, 64],
        dropout: float = 0.3,
    ):
        super().__init__()

        self.output_dim = output_dim
        layers = []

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
                    nn.Linear, out_features=hidden_dim, in_features=hidden_dims[i - 1]
                )

        layers.append(nn.Linear(in_features=hidden_dims[-1], out_features=output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
