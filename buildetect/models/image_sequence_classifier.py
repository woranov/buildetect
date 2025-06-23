from os import PathLike
from pathlib import Path
from typing import Self

import torch
import torch.nn as nn

from .image_feature_extractor import ImageFeatureExtractor


class ImageSequenceClassifier(nn.Module):
    def __init__(self, feature_model: ImageFeatureExtractor):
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
        feature_model: ImageFeatureExtractor,
        map_location: str | torch.device | None = None,
    ) -> Self:
        checkpoint = torch.load(save_path, map_location=map_location)

        model = cls(feature_model=feature_model, **checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model
