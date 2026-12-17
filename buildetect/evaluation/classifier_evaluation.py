import argparse
import json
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
from buildetect.evaluation.predictions import (
    THRESHOLD,
    read_split_manifest,
    score_predictions,
)
from buildetect.lightning.data.building_data import BuildingDataModule
from buildetect.lightning.models.image_sequence_classifier import (
    LightningImageSequenceClassifier,
)
from buildetect.models.image_feature_extractor import ImageFeatureExtractor

DatasetT: TypeAlias = Dataset[list[BuildingImageData]]


class Evaluation(NamedTuple):
    metrics: dict[str, float | int]
    building_predictions: pd.DataFrame
    image_predictions: pd.DataFrame

    def export(self, export_dir: Path, model_name: str, *, provenance: dict | None = None) -> None:
        model_export_dir = export_dir / model_name
        model_export_dir.mkdir(parents=True, exist_ok=True)

        metrics_df = pd.DataFrame(self.metrics, index=[model_name])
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
        if provenance is not None:
            (model_export_dir / "provenance.json").write_text(
                json.dumps(provenance, indent=2) + "\n"
            )


class EvaluationExport(NamedTuple):
    metrics: pd.DataFrame
    building_predictions: pd.DataFrame
    image_predictions: pd.DataFrame

    @classmethod
    def load(cls: type[Self], path: Path) -> Self:
        metrics = pd.read_csv(path / "metrics.csv", index_col=0)
        building_predictions = pd.read_csv(
            path / "building_predictions.csv", index_col="building_id", dtype={"building_id": str}
        )
        image_predictions = pd.read_csv(
            path / "image_predictions.csv", index_col="building_id", dtype={"building_id": str}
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
    model: LightningImageSequenceClassifier,
    dataset: DatasetT,
    batch_size: int = 4,
    num_workers: int = 0,
    device: str = "cpu",
) -> Evaluation:
    loader = make_dataloader(dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers)
    model = model.eval().to(device)
    frames = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Scoring buildings"):
            batch = cast(BuildingImageSequenceBatch, batch)
            lengths = batch["lengths"]
            logits = model(
                batch["image"].to(device), batch["img_age_norm"].to(device), lengths
            )
            probabilities = logits.squeeze(-1).sigmoid().cpu()
            for i, building_id in enumerate(batch["building_id"]):
                count = int(lengths[i])
                for j in range(count):
                    probability = probabilities[i, j].item()
                    frames.append({
                        "building_id": building_id,
                        "construction_year": batch["construction_year"][i].item(),
                        "construction_year_eligible": batch["construction_year_eligible"][i].item(),
                        "img_filename": batch["filename"][i][j],
                        "img_date": batch["date"][i][j],
                        "is_constructed": bool(batch["is_constructed"][i, j]),
                        "pred_prob": probability,
                    })
    return evaluate_frame_predictions(pd.DataFrame.from_records(frames), threshold=model.decision_threshold)


def evaluate_frame_predictions(
    frames: pd.DataFrame, *, threshold: float = THRESHOLD
) -> Evaluation:
    scores, buildings = score_predictions(frames, threshold=threshold)
    frames = frames.assign(pred_label=frames["pred_prob"].gt(threshold).astype(int))
    return Evaluation(scores, buildings, frames)


def restore_classifier(checkpoint: dict) -> LightningImageSequenceClassifier:
    state = checkpoint["state_dict"]
    if "feature_model.lstm.weight_ih_l0" not in state:
        raise ValueError("This is not a Lightning image sequence classifier checkpoint.")
    parameters = checkpoint.get("hyper_parameters", {})
    feature = parameters.get("feature_model")
    if isinstance(feature, ImageFeatureExtractor):
        config = dict(feature.config)
    elif isinstance(feature, dict):
        config = dict(feature["init_args"])
    else:
        config = {}
    config["pretrained_cnn_weights"] = None
    custom = config.get("pretrained_cnn") == "custom"
    conv_weight = state["feature_model.cnn.conv1.weight"]
    config["input_channels"] = conv_weight.shape[1]
    cnn_features = (
        state["feature_model.cnn.fc.weight"].shape[0] if custom else
        2048 if config.get("pretrained_cnn") == "resnet50" else 512
    )
    config["use_image_age"] = state["feature_model.lstm.weight_ih_l0"].shape[1] > cnn_features
    model = LightningImageSequenceClassifier(
        feature_model=ImageFeatureExtractor(**config),
        **{
            key: parameters[key]
            for key in ("use_soft_labels", "lr", "weight_decay")
            if key in parameters
        },
    )
    # Loss buffers have changed names across releases and are unused for inference.
    prefixes = ("feature_model.", "classifier.")
    prediction_weights = {key: value for key, value in state.items() if key.startswith(prefixes)}
    missing, unexpected = model.load_state_dict(prediction_weights, strict=False)
    if unexpected or any(key.startswith(prefixes) for key in missing):
        raise ValueError(f"Checkpoint architecture mismatch. Missing={missing}, unexpected={unexpected}")
    model.on_load_checkpoint(checkpoint)
    return model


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
        help="Override the checkpoint's input size. Older checkpoints default to 224.",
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
        help="Explicitly require a three-channel model.",
    )
    parser.add_argument("--buffer-size", type=int, help="Override the checkpoint's crop buffer in meters.")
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

    parser.add_argument(
        "--split", choices=("train", "test", "validation", "all"), default="test",
        help="Use the checkpoint's saved split. 'all' is for inspection and includes training buildings.",
    )
    parser.add_argument(
        "--split-manifest", type=Path,
        help="For older checkpoints, supply a verified CSV with building_id and split columns.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")
    # Checkpoints saved by this repository may contain the feature model in the
    # Lightning hyperparameters. Load only checkpoints you trust.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_splits = checkpoint.get("building_splits")
    if args.split_manifest:
        manifest = read_split_manifest(args.split_manifest)
        if saved_splits and any(set(manifest.get(k, ())) != set(v) for k, v in saved_splits.items()):
            parser.error("The supplied split manifest disagrees with the checkpoint.")
        saved_splits = manifest
    if args.split != "all" and not saved_splits:
        parser.error("No original split is recorded. Provide --split-manifest or use --split all for inspection.")
    if args.split != "all" and not saved_splits.get(args.split):
        parser.error(f"The split manifest has no {args.split} buildings.")

    settings = checkpoint.get("image_data_settings", {})
    image_size = args.img_size or settings.get("image_size", 224)
    buffer_size = args.buffer_size if args.buffer_size is not None else settings.get("buffer_size", 4)
    annotations_path = args.annotations_path or settings.get("validated_annotations_path")
    model = restore_classifier(checkpoint)
    del checkpoint
    add_polygon_mask = model.feature_model.config["input_channels"] == 4
    if args.no_polygon_mask and add_polygon_mask:
        parser.error("This checkpoint expects RGB and a polygon mask.")
    data = BuildingDataModule(
        dataset_dir=args.dataset_dir,
        load_imgs_via_zip=args.load_imgs_via_zip,
        image_size=image_size,
        buffer_size=buffer_size,
        validated_annotations_path=annotations_path,
        add_polygon_mask=add_polygon_mask,
        construction_cutoff=settings.get("construction_cutoff"),
        split_ids=saved_splits,
    )
    data.setup()
    if args.split == "train":
        dataset = data.train_dataset
    elif args.split == "test":
        dataset = data.test_dataset
    elif args.split == "validation":
        dataset = data.val_dataset
    else:
        dataset = ConcatDataset([data.train_dataset, data.val_dataset, data.test_dataset])
    if args.split != "all":
        evaluated_ids = set(dataset.image_metadata.index.get_level_values("building_id"))
        if evaluated_ids != set(saved_splits[args.split]):
            parser.error("Some buildings in the specified split have no image data.")

    model_name = args.name or (
        checkpoint_path.parent.parent.name
        if checkpoint_path.parent.name == "checkpoints" else checkpoint_path.stem
    )
    if args.split != "all" and not args.name:
        model_name += f"-{args.split}"
    evaluation = evaluate_classifier(
        model, dataset, batch_size=args.batch_size, num_workers=args.num_workers, device=args.device,
    )
    evaluation.export(
        export_dir=Path(args.output_dir),
        model_name=model_name,
        provenance={
            "checkpoint": str(checkpoint_path),
            "split": args.split,
            "split_manifest": str(args.split_manifest) if args.split_manifest else None,
            "annotations_path": annotations_path,
            "image_size": image_size,
            "buffer_size": buffer_size,
            "threshold": model.decision_threshold,
        },
    )
    print(f"Evaluation results saved to {args.output_dir}")
    pprint(evaluation.metrics)
    return 0


if __name__ == "__main__":
    exit(main())
