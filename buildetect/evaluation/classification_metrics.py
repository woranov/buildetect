import re

import torch
import torchmetrics
from torchmetrics import Metric

from buildetect.data import BuildingImageSequenceBatch
from buildetect.preprocess import to_date


def get_name(cls_name: str) -> str:
    """FirstConstructionIndexAccuracy -> first_construction_index_accuracy"""

    return "_".join(
        part for part in re.sub(r"([a-z])([A-Z])", r"\1_\2", cls_name).split("_")
    ).lower()


class ThresholdSearch(Metric):
    """Count exact first-frame matches per cutoff, preferring ties near 0.5."""

    thresholds = tuple(
        x / 1000 for x in sorted(range(250, 751, 25), key=lambda x: (abs(x - 500), x))
    )

    def __init__(self):
        super().__init__()
        counts = torch.zeros(len(self.thresholds), dtype=torch.long)
        self.add_state("correct", default=counts, dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, batch, probabilities):
        steps = probabilities.size(1)
        positions = torch.arange(steps, device=probabilities.device)
        valid = positions < batch["lengths"][:, None]
        # Use the same sentinel for sequences without a positive frame.
        target = torch.where(valid & batch["is_constructed"], positions, steps).amin(1)
        cuts = torch.tensor(self.thresholds, device=probabilities.device)
        positive = probabilities.float().unsqueeze(-1) > cuts
        first = torch.where(valid.unsqueeze(-1) & positive, positions[:, None], steps).amin(1)
        self.correct += (first == target[:, None]).sum(0)
        self.total += probabilities.size(0)

    def compute(self):
        return self.correct / self.total


class FirstConstructionIndexAccuracy(Metric):
    """Compute exact accuracy for first construction index prediction per building."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, batch: BuildingImageSequenceBatch, predictions: torch.Tensor):
        for batch_idx in range(len(batch["building_id"])):
            seq_len = int(batch["lengths"][batch_idx].item())

            sequence_is_constructed = batch["is_constructed"][batch_idx][:seq_len]
            sequence_predictions = predictions[batch_idx][:seq_len]

            real_first_construction_idx = None
            for i, is_constructed in enumerate(sequence_is_constructed):
                if is_constructed.item():
                    real_first_construction_idx = i
                    break

            preds_pos_probs = (sequence_predictions > 0.5).nonzero(as_tuple=True)[0]
            if preds_pos_probs.numel() > 0:
                pred_first_construction_idx = preds_pos_probs[0].item()
            else:
                pred_first_construction_idx = None

            if (
                real_first_construction_idx is not None
                and pred_first_construction_idx is not None
            ):
                self.correct += int(
                    real_first_construction_idx == pred_first_construction_idx
                )
                self.total += 1
            elif (
                real_first_construction_idx is None
                and pred_first_construction_idx is None
            ):
                self.correct += 1
                self.total += 1
            else:
                self.total += 1

    def compute(self):
        if self.total == 0:
            return torch.tensor(0.0)
        return torch.div(self.correct, self.total)


class FirstConstructionIndexOffByOneAccuracy(Metric):
    """Compute off-by-one accuracy for first construction index prediction per building."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, batch: BuildingImageSequenceBatch, predictions: torch.Tensor):
        for batch_idx in range(len(batch["building_id"])):
            seq_len = int(batch["lengths"][batch_idx].item())

            sequence_is_constructed = batch["is_constructed"][batch_idx][:seq_len]
            sequence_predictions = predictions[batch_idx][:seq_len]

            real_first_construction_idx = None
            for i, is_constructed in enumerate(sequence_is_constructed):
                if is_constructed.item():
                    real_first_construction_idx = i
                    break

            preds_pos_probs = (sequence_predictions > 0.5).nonzero(as_tuple=True)[0]
            if preds_pos_probs.numel() > 0:
                pred_first_construction_idx = preds_pos_probs[0].item()
            else:
                pred_first_construction_idx = None

            if (
                real_first_construction_idx is not None
                and pred_first_construction_idx is not None
            ):
                error = abs(real_first_construction_idx - pred_first_construction_idx)
                self.correct += int(error <= 1)
                self.total += 1
            elif (
                real_first_construction_idx is None
                and pred_first_construction_idx is None
            ):
                self.correct += 1
                self.total += 1
            else:
                self.total += 1

    def compute(self):
        if self.total == 0:
            return torch.tensor(0.0)
        return torch.div(self.correct, self.total)


class FirstConstructionDateRMSE(Metric):
    """Root Mean Squared Error between predicted first construction date and actual first construction date."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_state(
            "sum_squared_error", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, batch: BuildingImageSequenceBatch, predictions: torch.Tensor):
        for batch_idx in range(len(batch["building_id"])):
            seq_len = int(batch["lengths"][batch_idx].item())

            sequence_is_constructed = batch["is_constructed"][batch_idx][:seq_len]
            sequence_predictions = predictions[batch_idx][:seq_len]
            sequence_dates = batch["date"][batch_idx][:seq_len]

            real_first_construction_idx = None
            for i, is_constructed in enumerate(sequence_is_constructed):
                if is_constructed.item():
                    real_first_construction_idx = i
                    break

            preds_pos_probs = (sequence_predictions > 0.5).nonzero(as_tuple=True)[0]
            if preds_pos_probs.numel() > 0:
                pred_first_construction_idx = preds_pos_probs[0].item()
            else:
                pred_first_construction_idx = None

            if (
                real_first_construction_idx is not None
                and pred_first_construction_idx is not None
            ):
                real_date_str = sequence_dates[int(real_first_construction_idx)]
                pred_date_str = sequence_dates[int(pred_first_construction_idx)]

                real_date = to_date(real_date_str)
                pred_date = to_date(pred_date_str)

                real_year = (
                    real_date.year + (real_date.timetuple().tm_yday - 1) / 365.25
                )
                pred_year = (
                    pred_date.year + (pred_date.timetuple().tm_yday - 1) / 365.25
                )

                error = abs(real_year - pred_year)
                self.sum_squared_error += float(error**2)
                self.total += 1

    def compute(self):
        if self.total == 0:
            return torch.tensor(0.0)
        return torch.sqrt(torch.div(self.sum_squared_error, self.total))


class ConstructionYearRMSE(Metric):
    """Root Mean Squared Error for construction year prediction."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_state(
            "sum_squared_error", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, batch: BuildingImageSequenceBatch, predictions: torch.Tensor):
        eligible = batch.get("construction_year_eligible")
        for batch_idx in range(len(batch["building_id"])):
            if eligible is not None and not eligible[batch_idx]:
                continue
            seq_len = int(batch["lengths"][batch_idx].item())

            sequence_predictions = predictions[batch_idx][:seq_len]
            sequence_dates = batch["date"][batch_idx][:seq_len]

            preds_pos_probs = (sequence_predictions > 0.5).nonzero(as_tuple=True)[0]
            if preds_pos_probs.numel() > 0:
                pred_idx = int(preds_pos_probs[0].item())
                pred_date_str = sequence_dates[pred_idx]
                pred_date = to_date(pred_date_str)
                pred_year = pred_date.year

                true_construction_year = batch["construction_year"][batch_idx].item()

                error = abs(pred_year - true_construction_year)
                self.sum_squared_error += float(error**2)
                self.total += 1

    def compute(self):
        if self.total == 0:
            return self.sum_squared_error.new_tensor(float("nan"))
        return torch.sqrt(torch.div(self.sum_squared_error, self.total))


class FirstConstructionIndexOffset(Metric):
    """Compute the average absolute offset between predicted and true first construction index."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_state("sum_offset", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, batch: BuildingImageSequenceBatch, predictions: torch.Tensor):
        for batch_idx in range(len(batch["building_id"])):
            seq_len = int(batch["lengths"][batch_idx].item())

            sequence_is_constructed = batch["is_constructed"][batch_idx][:seq_len]
            sequence_predictions = predictions[batch_idx][:seq_len]

            real_first_construction_idx = None
            for i, is_constructed in enumerate(sequence_is_constructed):
                if is_constructed.item():
                    real_first_construction_idx = i
                    break

            preds_pos_probs = (sequence_predictions > 0.5).nonzero(as_tuple=True)[0]
            if preds_pos_probs.numel() > 0:
                pred_first_construction_idx = preds_pos_probs[0].item()
            else:
                pred_first_construction_idx = None

            if (
                real_first_construction_idx is not None
                and pred_first_construction_idx is not None
            ):
                offset = abs(real_first_construction_idx - pred_first_construction_idx)
                self.sum_offset += float(offset)
                self.total += 1

    def compute(self):
        if self.total == 0:
            return torch.tensor(0.0)
        return torch.div(self.sum_offset, self.total)


class TorchMetricsAdapter:
    """Adapter to make standard torchmetrics work with our BuildingImageData signature."""

    def __init__(self, metric: torchmetrics.Metric, name: str | None = None, *, hard_labels: bool = False):
        self.metric = metric
        self.name = name or metric.__class__.__name__
        self.hard_labels = hard_labels

    def reset(self):
        self.metric.reset()

    def update(self, batch: BuildingImageSequenceBatch, predictions: torch.Tensor):
        targets_list = []
        predictions_list = []

        for batch_idx in range(len(batch["building_id"])):
            seq_len = int(batch["lengths"][batch_idx].item())

            sequence_is_constructed = batch["is_constructed"][batch_idx][:seq_len]
            sequence_predictions = predictions[batch_idx][:seq_len]

            targets_list.extend(sequence_is_constructed.tolist())
            predictions_list.extend(sequence_predictions.tolist())

        targets = torch.tensor(targets_list, dtype=torch.long)
        preds = torch.tensor(predictions_list)
        if self.hard_labels:
            preds = preds.gt(0.5).long()
        self.metric.update(preds, targets)

    def compute(self):
        return self.metric.compute()

    def __getattr__(self, name):
        return getattr(self.metric, name)


class BuildingEvaluationMetrics:
    """Collection of building-specific evaluation metrics."""

    def __init__(self, include_standard_metrics: bool = True):
        self.first_construction_accuracy = FirstConstructionIndexAccuracy()
        self.first_construction_off_by_one = FirstConstructionIndexOffByOneAccuracy()
        self.first_construction_index_offset = FirstConstructionIndexOffset()
        self.first_construction_date_rmse = FirstConstructionDateRMSE()
        self.construction_year_rmse = ConstructionYearRMSE()

        self.metrics = [
            self.first_construction_accuracy,
            self.first_construction_off_by_one,
            self.first_construction_index_offset,
            self.first_construction_date_rmse,
            self.construction_year_rmse,
        ]

        if include_standard_metrics:
            self.metrics.extend(
                [
                    TorchMetricsAdapter(
                        torchmetrics.Accuracy(task="binary", num_classes=2),
                        name="BinaryAccuracy",
                    ),
                    TorchMetricsAdapter(
                        torchmetrics.Accuracy(
                            task="multiclass", num_classes=2, average="macro"
                        ),
                        name="BinaryAccuracyMacro",
                        hard_labels=True,
                    ),
                    TorchMetricsAdapter(
                        torchmetrics.Precision(task="binary", num_classes=2),
                        name="BinaryPrecision",
                    ),
                    TorchMetricsAdapter(
                        torchmetrics.Recall(task="binary", num_classes=2),
                        name="BinaryRecall",
                    ),
                    TorchMetricsAdapter(
                        torchmetrics.F1Score(task="binary", num_classes=2),
                        name="BinaryF1Score",
                    ),
                    TorchMetricsAdapter(
                        torchmetrics.AUROC(task="binary", num_classes=2),
                        name="BinaryAUROC",
                    ),
                ]
            )

    def add_metric(self, metric, name: str | None = None):
        if isinstance(metric, torchmetrics.Metric) and not hasattr(metric, "update"):
            adapted_metric = TorchMetricsAdapter(metric, name)
            self.metrics.append(adapted_metric)
        else:
            if name:
                metric.name = name
            self.metrics.append(metric)

    def reset(self):
        for metric in self.metrics:
            metric.reset()

    def update(self, batch: BuildingImageSequenceBatch, predictions: torch.Tensor, threshold: float = 0.5):
        labels = predictions.gt(threshold).float()
        for metric in self.metrics:
            metric.update(batch, predictions if getattr(metric, "name", None) == "BinaryAUROC" else labels)

    def compute(self) -> dict[str, torch.Tensor]:
        results = {}
        for metric in self.metrics:
            if hasattr(metric, "name"):
                metric_name = metric.name
            else:
                metric_name = metric.__class__.__name__

            metric_name = get_name(metric_name)
            results[metric_name] = metric.compute()
        return results
