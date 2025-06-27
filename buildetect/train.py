import argparse
import logging
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Subset, random_split

from buildetect.data import (
    DEFAULT_DATASET_DIR,
    BuildingImageData,
    BuildingImageDataset,
    BuildingImageSequenceDataset,
    make_dataloader,
)
from buildetect.model import ImageSequenceClassifier

# TODO: use pytorch-lightning

logger = logging.getLogger(__name__ if __name__ != "__main__" else "buildetect.train")


def train_epoch(
    model: ImageSequenceClassifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    num_epochs: int,
) -> float:
    model.train()
    total_loss = 0
    processed_batches = 0

    for i, batch in enumerate(dataloader):
        images = batch["image"].to(device)  # (batch_size, max_seq_len, C, H, W)
        is_constructed_labels = batch["is_constructed"].to(
            device
        )  # (batch_size, max_seq_len)
        lengths = batch[
            "lengths"
        ].cpu()  # (batch_size), must be on CPU for pack_padded_sequence

        targets = is_constructed_labels.float()  # (batch_size, max_seq_len)

        optimizer.zero_grad()

        outputs = model(images)  # (batch_size, max_seq_len, 1)
        outputs = outputs.squeeze(-1)  # (batch_size, max_seq_len)

        # ignore paddings
        mask = (torch.arange(images.size(1))[None, :].to(device)) < (
            lengths[:, None].to(device)
        )

        masked_outputs = outputs[mask]
        masked_targets = targets[mask]

        loss = criterion(masked_outputs, masked_targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        processed_batches += 1

        if (i + 1) % 20 == 0:
            logger.info(
                f"epoch [{epoch + 1}/{num_epochs}], batch [{i + 1}/{len(dataloader)}], loss: {loss.item():.4f}"
            )

    avg_loss = total_loss / processed_batches if processed_batches > 0 else 0
    return avg_loss


class Metrics(NamedTuple):
    avg_loss: float
    accuracy: float
    balanced_accuracy: float
    mcc: float
    precision: float
    recall: float
    f1: float

    def log(self, prefix: str = "") -> None:
        if prefix and not prefix.endswith(" "):
            prefix += " "

        logger.info(f"{prefix}avg_loss: {self.avg_loss:.4f}")
        logger.info(f"{prefix}accuracy: {self.accuracy:.4f}")
        logger.info(f"{prefix}balanced_accuracy: {self.balanced_accuracy:.4f}")
        logger.info(f"{prefix}mcc: {self.mcc:.4f}")
        logger.info(f"{prefix}precision: {self.precision:.4f}")
        logger.info(f"{prefix}recall: {self.recall:.4f}")
        logger.info(f"{prefix}f1: {self.f1:.4f}")


def validate_epoch(
    model: ImageSequenceClassifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Metrics:
    model.eval()
    total_loss = 0
    total_correct_images = 0
    total_images = 0
    all_targets = []
    all_outputs = []
    processed_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            is_constructed_labels = batch["is_constructed"].to(device)
            lengths = batch["lengths"].cpu()
            targets = is_constructed_labels.float()

            outputs = model(images).squeeze(-1)

            # ignore paddings
            mask = torch.arange(images.size(1))[None, :].to(device) < lengths[
                :, None
            ].to(device)
            masked_outputs = outputs[mask]
            masked_targets = targets[mask]

            loss = criterion(masked_outputs, masked_targets)
            total_loss += loss.item()

            preds = (torch.sigmoid(masked_outputs) > 0.5).float()
            all_targets.extend(masked_targets.cpu().numpy())
            all_outputs.extend(preds.cpu().numpy())

            total_correct_images += (preds == masked_targets).sum().item()
            total_images += masked_targets.numel()
            processed_batches += 1

    avg_loss = total_loss / processed_batches if processed_batches > 0 else 0
    accuracy = total_correct_images / total_images if total_images > 0 else 0

    balanced_accuracy = balanced_accuracy_score(all_targets, all_outputs)
    mcc = matthews_corrcoef(all_targets, all_outputs)
    precision = precision_score(all_targets, all_outputs)
    recall = recall_score(all_targets, all_outputs)
    f1 = f1_score(all_targets, all_outputs)

    assert isinstance(f1, float)
    assert isinstance(precision, float)
    assert isinstance(recall, float)

    return Metrics(
        avg_loss=avg_loss,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        mcc=mcc,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def get_loss_pos_weight(
    metadata: pd.DataFrame, train_dataset: Subset[list[BuildingImageData]]
):
    train_metadata = metadata.iloc[list(train_dataset.indices)]

    def calc_neg_to_pos(series):
        n_neg = (series == 0).sum()
        n_pos = (series == 1).sum()
        return n_neg / max(n_pos, 1)

    building_ratios = train_metadata.groupby(level="building_id")[
        "is_constructed"
    ].apply(calc_neg_to_pos)
    avg_ratio = building_ratios.mean()

    logger.info(f"bce-loss positive label weight: {avg_ratio:.4f}")
    return torch.tensor(avg_ratio)


def main(args):
    device = None
    if args.use_cuda:
        try:
            import torch_directml  # pyright: ignore[reportMissingImports]

            device = torch_directml.device()
        except ImportError:
            device = torch.device("cuda") if torch.cuda.is_available() else None

    if device is None:
        device = torch.device("cpu")

    logger.info(f"using device: {device}")

    img_seq_dataset = BuildingImageSequenceDataset.from_image_dataset(
        BuildingImageDataset.load(
            dataset_dir=args.dataset_dir,
            image_metadata_path=args.img_metadata_file,
            building_metadata_path=args.building_metadata_file,
            load_imgs_via_zip=args.load_via_zips,
        ),
    )
    # dataset = Subset(img_seq_dataset, range(100))
    dataset = img_seq_dataset

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [0.8, 0.1, 0.1], generator=torch.Generator().manual_seed(42)
    )

    train_loader = make_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    val_loader = make_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    test_loader = make_dataloader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = ImageSequenceClassifier(
        lstm_hidden_dim=args.lstm_hidden_dim,
        lstm_layers=args.lstm_layers,
        pretrained_cnn=args.pretrained_cnn,
        pretrained_cnn_weights=args.cnn_weights,
        cnn_trainable_layers=args.cnn_trainable_layers,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=get_loss_pos_weight(
            img_seq_dataset.image_metadata, train_dataset=train_dataset
        ).to(device)
    )
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_mcc = -1.0

    for epoch in range(args.epochs):
        logger.info(f"--- epoch {epoch + 1}/{args.epochs} ---")
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )
        logger.info(
            f"[epoch {epoch + 1}/{args.epochs}] training loss: {train_loss:.4f}"
        )

        epoch_metrics = validate_epoch(model, val_loader, criterion, device)
        epoch_metrics.log(prefix=f"[epoch {epoch + 1}/{args.epochs}] ")

        if epoch_metrics.mcc > best_val_mcc:
            best_val_mcc = epoch_metrics.mcc
            model_save_path = (
                Path(args.save_dir) / f"{args.experiment_name}_best_model.pth"
            )
            model_save_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(model_save_path)
            logger.info(
                f"saved best model to {model_save_path} with validation MCC score: {epoch_metrics.mcc:.4f}"
            )

        if args.checkpoint_every > 0 and (epoch + 1) % args.checkpoint_every == 0:
            filename = f"{args.experiment_name}_epoch={epoch + 1}_l={epoch_metrics.avg_loss:.4f}_mcc={epoch_metrics.mcc:.4f}_f1={epoch_metrics.f1:.4f}.pth"
            model_save_path = Path(args.save_dir) / filename
            model_save_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(model_save_path)
            logger.info(f"saved model checkpoint to {model_save_path}")

    logger.info("training finished")
    logger.info(f"best validation MCC score: {best_val_mcc:.4f}")

    logger.info("evaluating on test set")
    test_metrics = validate_epoch(model, test_loader, criterion, device)
    test_metrics.log(prefix="[test set] ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.HelpFormatter)
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help=f"dataset directory (default: {DEFAULT_DATASET_DIR.relative_to(Path.cwd())})",
    )
    parser.add_argument(
        "--img-metadata-file",
        type=str,
        default=None,
        help="path to metadata parquet file (default: <dataset-dir>/image_metadata.parquet)",
    )
    parser.add_argument(
        "--building-metadata-file",
        type=str,
        default=None,
        help="path to building metadata parquet file (default: <dataset-dir>/building_metadata.parquet)",
    )
    parser.add_argument(
        "--load-via-zips",
        "--zips",
        action="store_true",
        dest="load_via_zips",
        default=False,
        help="load images from zips (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="batch size for training (default: %(default)s)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="number of training epochs (default: %(default)s)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "--force-cpu",
        action="store_false",
        dest="use_cuda",
        default=True,
        help="use CPU only (default: use CUDA if available)",
    )

    parser.add_argument(
        "--lstm-hidden-dim",
        type=int,
        default=512,
        help="LSTM hidden dimensions (default: %(default)s)",
    )
    parser.add_argument(
        "--lstm-layers",
        type=int,
        default=1,
        help="number of LSTM layers (default: %(default)s)",
    )
    parser.add_argument(
        "--pretrained-cnn",
        type=str,
        default="resnet18",
        choices=["resnet18", "resnet50"],
        help="CNN backbone (default: %(default)s)",
    )
    parser.add_argument(
        "--cnn-weights",
        type=str,
        default="DEFAULT",
        help="pretrained CNN weights (default: %(default)s, 'MOCO' for pre-trained MoCo resnet50 weights)",
    )
    parser.add_argument(
        "--cnn-trainable-layers",
        type=int,
        default=2,
        help="CNN layers to unfreeze (-1 for all, default: %(default)s)",
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="./saved_models",
        help="directory to save trained models (default: %(default)s)",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="cnn_lstm",
        help="name for this experiment run (default: %(default)s)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="save model checkpoint every N epochs (0 to disable, default: %(default)s)",
    )

    args = parser.parse_args()

    if args.dataset_dir is None:
        args.dataset_dir = DEFAULT_DATASET_DIR
    else:
        args.dataset_dir = Path(args.dataset_dir)

    if args.img_metadata_file is not None:
        args.img_metadata_file = Path(args.img_metadata_file)

    if args.building_metadata_file is not None:
        args.building_metadata_file = Path(args.building_metadata_file)

    main(args)
