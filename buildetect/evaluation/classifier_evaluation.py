import argparse
from collections.abc import Iterator
from pathlib import Path
from pprint import pprint
from typing import NamedTuple, Self, TypeAlias, cast

import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset
from tqdm.auto import tqdm

from buildetect.data import (
    DEFAULT_DATASET_DIR,
    BuildingImageData,
    BuildingImageSequenceBatch,
    make_dataloader,
)
from buildetect.evaluation.classification_metrics import BuildingEvaluationMetrics
from buildetect.lightning.data.building_data import BuildingDataModule
from buildetect.lightning.models.image_sequence_classifier import (
    LightningImageSequenceClassifier,
)
from buildetect.model import ImageSequenceClassifier
from buildetect.preprocess import to_date

DatasetT: TypeAlias = Dataset[list[BuildingImageData]]


class Evaluation(NamedTuple):
    metrics: BuildingEvaluationMetrics
    building_predictions: pd.DataFrame
    image_predictions: pd.DataFrame

    def export(self, export_dir: Path, model_name: str) -> None:
        model_export_dir = export_dir / model_name
        model_export_dir.mkdir(parents=True, exist_ok=True)

        metrics_df = pd.DataFrame(self.metrics.compute(), index=[model_name]).astype(
            float
        )
        metrics_df.index.name = "model"
        metrics_df.to_csv(model_export_dir / "metrics.csv")

        building_predictions_with_model = self.building_predictions.copy()
        building_predictions_with_model.insert(0, "model", model_name)

        timedelta_cols = building_predictions_with_model.select_dtypes(
            include=["timedelta"]
        ).columns
        for col in timedelta_cols:
            building_predictions_with_model[col] = (
                building_predictions_with_model[col].dt.days / 365.25
            )

        building_predictions_with_model.to_csv(
            model_export_dir / "building_predictions.csv", index=False
        )

        image_predictions_with_model = self.image_predictions.copy()
        image_predictions_with_model.insert(0, "model", model_name)
        image_predictions_with_model.to_csv(
            model_export_dir / "image_predictions.csv", index=False
        )


class EvaluationExport(NamedTuple):
    metrics: pd.DataFrame
    building_predictions: pd.DataFrame
    image_predictions: pd.DataFrame

    @classmethod
    def load(cls: type[Self], path: Path) -> Self:
        metrics = pd.read_csv(path / "metrics.csv", index_col=0)
        building_predictions = pd.read_csv(
            path / "building_predictions.csv", index_col="building_id"
        )
        image_predictions = pd.read_csv(
            path / "image_predictions.csv", index_col="building_id"
        )

        return cls(
            metrics=metrics,
            building_predictions=building_predictions,
            image_predictions=image_predictions,
        )

    def batch(self, batch_size: int = 1000) -> Iterator[Self]:
        total_rows = len(self.building_predictions)
        for start in range(0, total_rows, batch_size):
            end = min(start + batch_size, total_rows)

            batch_building_predictions = self.building_predictions.iloc[start:end]
            batch_image_predictions = self.image_predictions.loc[
                batch_building_predictions.index
            ]

            yield type(self)(
                metrics=self.metrics,
                building_predictions=batch_building_predictions,
                image_predictions=batch_image_predictions,
            )


def evaluate_classifier(
    model: LightningImageSequenceClassifier | ImageSequenceClassifier,
    dataset: DatasetT,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Evaluation:
    dataloader = make_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    individual_predictions = []
    "cols: building_id, construction_year, img_filename, img_date, is_constructed, pred_label, pred_prob"
    building_predictions = []
    "cols: building_id, construction_year, true_img_date, pred_img_date, pred_prob, is_correct, offset_img_idx, offset_img_idx_abs, error_construction_year, error_construction_year_abs, error_first_img_date"

    metrics = BuildingEvaluationMetrics()

    def forward(
        img_batch: torch.Tensor, img_age_batch: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(model, LightningImageSequenceClassifier):
            return model.forward(img_batch, img_age_batch, lengths)

        return model.forward(img_batch)

    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader):
            batch = cast(BuildingImageSequenceBatch, batch)
            images = batch["image"]
            img_ages = batch["img_age_norm"]
            targets = batch["is_constructed"].float()
            lengths = batch["lengths"]
            outputs = forward(images, img_ages, lengths)

            outputs = outputs.squeeze(-1)  # [batch_size, seq_len]
            lengths_cpu = lengths.cpu()

            output_probs = torch.sigmoid(outputs)
            output_labels = (output_probs > 0.5).int()

            metrics.update(batch, output_probs)

            for i in range(len(batch["building_id"])):
                seq_len = int(lengths_cpu[i].item())

                building_id = batch["building_id"][i]
                construction_year = batch["construction_year"][i].item()
                img_filenames = batch["filename"][i][:seq_len]
                img_dates = batch["date"][i][:seq_len]
                is_constructed = targets[i][:seq_len].cpu().numpy()
                pred_labels = output_labels[i][:seq_len].cpu().numpy()
                pred_probs = output_probs[i][:seq_len].cpu().numpy()

                for j in range(seq_len):
                    individual_predictions.append(
                        {
                            "building_id": building_id,
                            "construction_year": construction_year,
                            "img_filename": img_filenames[j],
                            "img_date": img_dates[j],
                            "is_constructed": bool(is_constructed[j]),
                            "pred_label": int(pred_labels[j]),
                            "pred_prob": float(pred_probs[j]),
                        }
                    )

                seq_targets = targets[i][:seq_len]
                seq_output_labels = output_labels[i][:seq_len]
                seq_output_probs = output_probs[i][:seq_len]
                seq_dates = batch["date"][i][:seq_len]

                predicted_img_idx = None
                predicted_img_date = None

                true_img_idx = None
                true_img_date = None

                try:
                    predicted_img_indices = seq_output_labels.nonzero(as_tuple=False)[
                        :, 0
                    ]
                    if len(predicted_img_indices) > 0:
                        predicted_img_idx = int(predicted_img_indices[0].item())
                        predicted_img_date = to_date(seq_dates[predicted_img_idx])
                    else:
                        predicted_img_date = None
                except (IndexError, RuntimeError):
                    pass

                try:
                    true_img_indices = seq_targets.nonzero(as_tuple=False)[:, 0]
                    if len(true_img_indices) > 0:
                        true_img_idx = int(true_img_indices[0].item())
                        true_img_date = to_date(seq_dates[true_img_idx])
                    else:
                        true_img_date = None
                except (IndexError, RuntimeError):
                    pass

                building_predictions.append(
                    {
                        "building_id": batch["building_id"][i],
                        "construction_year": batch["construction_year"][i].item(),
                        "true_img_date": true_img_date,
                        "pred_img_date": predicted_img_date,
                        "true_img_idx": true_img_idx,
                        "pred_img_idx": predicted_img_idx,
                        "pred_prob": seq_output_probs.cpu().numpy()[predicted_img_idx]
                        if predicted_img_idx is not None
                        else None,
                    }
                )

    individual_predictions_df = pd.DataFrame(individual_predictions)
    building_predictions_df = pd.DataFrame(building_predictions)
    building_predictions_df["is_correct"] = (
        building_predictions_df["pred_img_date"]
        == building_predictions_df["true_img_date"]
    )
    building_predictions_df["offset_img_idx"] = (
        building_predictions_df["pred_img_idx"]
        - building_predictions_df["true_img_idx"]
    )
    building_predictions_df["offset_img_idx_abs"] = building_predictions_df[
        "offset_img_idx"
    ].abs()
    building_predictions_df["construction_year_as_date"] = building_predictions_df[
        "construction_year"
    ].map(lambda x: pd.to_datetime(f"{x}-07-02"))
    building_predictions_df["error_construction_year"] = (
        building_predictions_df["construction_year_as_date"]
        - building_predictions_df["pred_img_date"]
    )
    building_predictions_df["error_construction_year_abs"] = building_predictions_df[
        "error_construction_year"
    ].abs()
    building_predictions_df["error_first_img_date"] = (
        building_predictions_df["true_img_date"]
        - building_predictions_df["pred_img_date"]
    )
    building_predictions_df["error_first_img_date_abs"] = building_predictions_df[
        "error_first_img_date"
    ].abs()

    return Evaluation(
        metrics=metrics,
        building_predictions=building_predictions_df,
        image_predictions=individual_predictions_df,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate image sequence classifier")
    parser.add_argument(
        "checkpoint_path", type=str, help="Path to the model checkpoint"
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=DEFAULT_DATASET_DIR,
        help="Path to the dataset directory (default: ./dataset)",
    )
    parser.add_argument(
        "--load-imgs-via-zip",
        action="store_true",
        help="Whether to load images via zip file",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Image size (default: 224)",
    )
    parser.add_argument(
        "--annotations-path",
        type=str,
        default=None,
        help="Path to the annotations CSV file",
    )
    parser.add_argument(
        "--no-polygon-mask",
        action="store_true",
        help="Whether the model was trained without a fourth channel",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Name of the model for export (default: derived from checkpoint path)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="./evaluation_results",
        help="Directory to save evaluation results (default: ./evaluation_results)",
    )

    args = parser.parse_args()
    print(args)

    data = BuildingDataModule(
        dataset_dir=args.dataset_dir,
        load_imgs_via_zip=args.load_imgs_via_zip,
        image_size=args.img_size,
        validated_annotations_path=args.annotations_path,
        add_polygon_mask=not args.no_polygon_mask,
    )

    data.setup()
    dataset = ConcatDataset([data.train_dataset, data.val_dataset])

    # dataset_trimmed = Subset(dataset, range(0, 1000))
    dataset_trimmed = dataset

    checkpoint_path = Path(args.checkpoint_path).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path {checkpoint_path} does not exist.")

    model = LightningImageSequenceClassifier.load_from_checkpoint(checkpoint_path)
    model_name = (
        args.name
        or (
            # .../lightning_logs/version_74/checkpoints/epoch=8-step=10485.ckpt
            checkpoint_path.parts[-3]
        )
    )

    evaluation = evaluate_classifier(model=model, dataset=dataset_trimmed)

    evaluation.export(
        export_dir=Path(args.output_dir),
        model_name=model_name,
    )

    print(f"Evaluation results saved to {args.output_dir}")
    pprint(evaluation.metrics.compute())

    return 0


if __name__ == "__main__":
    exit(main())
