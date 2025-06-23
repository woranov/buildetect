import lightning as L
import torch
import torchmetrics
from torch import nn

from buildetect.data import BuildingImageSequenceBatch, BuildingImageSequenceDataset
from buildetect.lightning.data.building_data import BuildingDataModule
from buildetect.models.fusion_regressor import FusionRegressor
from buildetect.models.image_feature_extractor import ImageFeatureExtractor
from buildetect.models.metadata_mlp import MetadataMLP


class LightningFusionRegressor(L.LightningModule):
    def __init__(
        self,
        img_feature_model: ImageFeatureExtractor | None = None,
        meta_model: MetadataMLP | None = None,
        img_feature_model_ckpt_path: str | None = None,
        hidden_dims: list[int] = [128, 64],
        dropout: float = 0.3,
        lr: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        img_feature_model = (
            img_feature_model
            if img_feature_model is not None
            else ImageFeatureExtractor()
        )
        meta_model = meta_model if meta_model is not None else MetadataMLP()

        if img_feature_model_ckpt_path:
            img_feature_model.load_state_dict(
                torch.load(img_feature_model_ckpt_path, map_location="cpu"),
                strict=False,
            )

        self.fusion_model = FusionRegressor(
            img_feature_model=img_feature_model,
            meta_model=meta_model,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        self.lr = lr
        self.loss = nn.MSELoss()

        self.train_rmse = torchmetrics.MeanSquaredError(squared=False)
        self.val_rmse = torchmetrics.MeanSquaredError(squared=False)
        self.transformer = None

    def on_train_start(self) -> None:
        dataloader = self.trainer.train_dataloader

        assert dataloader is not None
        assert isinstance(dataloader.dataset, BuildingImageSequenceDataset)

        self.transformer = dataloader.dataset.image_dataset.building_transformer

    def forward(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        img_batch = batch["image"]
        img_age_batch = batch["img_age_norm"]
        meta_features = batch["building_metadata"]
        lengths = batch["lengths"]
        out = self.fusion_model(img_batch, img_age_batch, lengths, meta_features)

        return out.squeeze(-1)

    def _shared_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int, stage: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        preds = self(batch, batch_idx)
        targets = batch["building_age_norm"].float()
        loss = self.loss(preds, targets)

        return loss, preds, targets

    def training_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "train")
        batch_size = targets.size(0)

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        if self.transformer is not None:
            target_years = self.transformer.inverse_scale_building_age(
                targets.cpu().numpy()
            )
            pred_years = self.transformer.inverse_scale_building_age(
                preds.cpu().detach().numpy()
            )
            self.train_rmse(
                torch.tensor(pred_years, device=self.device),
                torch.tensor(target_years, device=self.device),
            )
            self.log(
                "train_rmse",
                self.train_rmse,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )

        return loss

    def validation_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "val")
        batch_size = targets.size(0)

        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        if self.transformer is not None:
            target_years = self.transformer.inverse_scale_building_age(
                targets.cpu().numpy()
            )
            pred_years = self.transformer.inverse_scale_building_age(
                preds.cpu().detach().numpy()
            )
            self.val_rmse(
                torch.tensor(pred_years, device=self.device),
                torch.tensor(target_years, device=self.device),
            )
            self.log(
                "val_rmse",
                self.val_rmse,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )

        return loss

    def test_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        loss, preds, targets = self._shared_step(batch, batch_idx, "test")
        batch_size = targets.size(0)

        self.log(
            "test_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        return loss

    def prediction_step(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        preds = self(batch, batch_idx)
        return preds

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer


def cli():
    from lightning.pytorch.cli import LightningCLI

    return LightningCLI(
        LightningFusionRegressor,
        BuildingDataModule,
        seed_everything_default=42,
    )


if __name__ == "__main__":
    cli()
