import logging
import random
from pathlib import Path
from pprint import pprint

import torch

from buildetect.data import (
    BuildingImageData,
    BuildingImageSequenceDataset,
    collate_building_series,
)
from buildetect.model import ImageSequenceClassifier

logger = logging.getLogger(__name__)


def predict_sequence(
    model: ImageSequenceClassifier, building_img_sequence: list[BuildingImageData]
) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        img_batch = collate_building_series([building_img_sequence])["image"]

        logits = model(img_batch)

    probababilities = torch.sigmoid(logits)

    return probababilities.squeeze(0)


def predict_first_construction(
    model: ImageSequenceClassifier, building_img_sequence: list[BuildingImageData]
) -> BuildingImageData | None:
    probabilities = predict_sequence(model, building_img_sequence)

    # get index of first image with probability >= 0.5
    first_construction_index = (probabilities >= 0.5).nonzero(as_tuple=True)[0]

    if first_construction_index.numel() == 0:
        return None

    item = building_img_sequence[int(first_construction_index[0].item())]
    return item


def main():
    dataset = BuildingImageSequenceDataset()
    model = ImageSequenceClassifier.from_saved(
        Path("./saved_models/cnn_lstm2_best_model.pth")
    )

    while True:
        idx = random.randint(0, len(dataset) - 1)

        building_img_sequence = dataset[idx]

        logger.info(f"predicting {building_img_sequence[0]['building_id']}")

        true_labels = [img_data["is_constructed"] for img_data in building_img_sequence]

        predicted_labels = predict_sequence(model, building_img_sequence)
        predicted_labels = predicted_labels.flatten().tolist()

        pprint(
            [
                (bool(true_label), predicted_label)
                for true_label, predicted_label in zip(true_labels, predicted_labels)
            ]
        )

        _ = input("Any key to continue or Ctrl+C to exit... ")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("exiting")
