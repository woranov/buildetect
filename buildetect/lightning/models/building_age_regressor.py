import lightning as L
import torch
import torchmetrics
from torch import nn

from buildetect.data import BuildingImageSequenceBatch, BuildingImageSequenceDataset
from buildetect.lightning.data.building_data import BuildingDataModule
from buildetect.models.image_feature_extractor import ImageFeatureExtractor
from buildetect.models.metadata_mlp import MetadataMLP


def extract_final_lstm_output(lstm: nn.LSTM, h_n: torch.Tensor) -> torch.Tensor:
    num_directions = 2 if lstm.bidirectional else 1
    start = (lstm.num_layers - 1) * num_directions
    end = start + num_directions
    final_layer = h_n[start:end]  # (D, B, H)
    return final_layer.transpose(0, 1).reshape(h_n.shape[1], -1)  # (B, D * H)


class SelfAttentionPooling(nn.Module):
    """Self-attention to find construction transition patterns in image sequence"""

    def __init__(self, lstm_dim: int, num_heads: int = 2, dropout: float = 0.1):
        super().__init__()

        self.self_attention = nn.MultiheadAttention(
            embed_dim=lstm_dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )

        self.pooling_attention = nn.Linear(lstm_dim, 1)

    def forward(
        self, lstm_outputs: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        B, S, D = lstm_outputs.shape

        padding_mask = (
            torch.arange(S, device=lstm_outputs.device)[None, :] >= lengths[:, None]
        )

        self_attended, self_weights = self.self_attention(
            query=lstm_outputs,
            key=lstm_outputs,
            value=lstm_outputs,
            key_padding_mask=padding_mask,
        )

        pool_scores = self.pooling_attention(self_attended).squeeze(-1)  # (B, S)
        pool_scores.masked_fill_(padding_mask, float("-inf"))
        pool_weights = torch.softmax(pool_scores, dim=-1)  # (B, S)

        pooled = torch.sum(self_attended * pool_weights.unsqueeze(-1), dim=1)  # (B, D)

        return pooled


class CrossModalAttention(nn.Module):
    """Let metadata guide attention over image sequence"""

    def __init__(
        self, img_dim: int, meta_dim: int, hidden_dim: int = 64, num_heads: int = 2
    ):
        super().__init__()

        self.img_proj = nn.Linear(img_dim, hidden_dim)
        self.meta_proj = nn.Linear(meta_dim, hidden_dim)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True, dropout=0.1
        )

    def forward(
        self,
        img_sequence: torch.Tensor,
        meta_features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        B, S = img_sequence.shape[:2]

        img_proj = self.img_proj(img_sequence)  # (B, S, hidden_dim)
        meta_proj = self.meta_proj(meta_features).unsqueeze(1)  # (B, 1, hidden_dim)

        padding_mask = (
            torch.arange(S, device=img_sequence.device)[None, :] >= lengths[:, None]
        )

        attended, attention_weights = self.cross_attention(
            query=meta_proj,  # "Given this building type..."
            key=img_proj,  # "...look at these temporal features..."
            value=img_proj,  # "...and extract relevant information"
            key_padding_mask=padding_mask,
        )

        return attended.squeeze(1)  # (B, hidden_dim)


class LightningFusionRegressor(L.LightningModule):
    def __init__(
        self,
        img_feature_model: ImageFeatureExtractor | None = None,
        meta_model: MetadataMLP | None = None,
        img_feature_model_ckpt_path: str | None = None,
        hidden_dims: list[int] = [128, 64],
        dropout: float = 0.3,
        lr: float = 5e-5,
        gradient_clip_val: float = 1.0,
        weight_decay: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        img_feature_model = (
            img_feature_model
            if img_feature_model is not None
            else ImageFeatureExtractor()
        )
        self.meta_model = meta_model if meta_model is not None else MetadataMLP()

        if img_feature_model_ckpt_path:
            img_feature_model.load_state_dict(
                torch.load(img_feature_model_ckpt_path, map_location="cpu"),
                strict=False,
            )

        self.img_feature_model = img_feature_model

        self.age_embed_dim = 32
        lstm_hidden_size = img_feature_model.lstm.hidden_size
        lstm_num_directions = 2 if img_feature_model.lstm.bidirectional else 1
        self.img_output_dim = lstm_hidden_size * lstm_num_directions
        self.meta_output_dim = self.meta_model.output_dim

        self.img_age_embed = nn.Linear(1, self.age_embed_dim)

        self.self_attention_pooling = SelfAttentionPooling(
            lstm_dim=self.img_output_dim + self.age_embed_dim,  # Include age dimension
            num_heads=2,
            dropout=0.1,
        )

        cross_attn_dim = 64
        self.cross_attention = CrossModalAttention(
            img_dim=self.img_output_dim + self.age_embed_dim,  # Include age dimension
            meta_dim=self.meta_output_dim,
            hidden_dim=cross_attn_dim,
            num_heads=2,
        )

        fusion_layers: list[nn.Module] = []

        def add_fusion_layer(
            layer_cls: type[nn.Linear], *, out_features: int, **kwargs
        ):
            fusion_layers.extend(
                [
                    layer_cls(out_features=out_features, **kwargs),
                    nn.LayerNorm(out_features),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )

        for i, hidden_dim in enumerate(hidden_dims):
            if i == 0:
                add_fusion_layer(nn.LazyLinear, out_features=hidden_dim)
            else:
                add_fusion_layer(
                    nn.Linear,
                    in_features=hidden_dims[i - 1],
                    out_features=hidden_dim,
                )

        fusion_layers.append(nn.Linear(in_features=hidden_dims[-1], out_features=1))

        self.dropout = nn.Dropout(dropout)
        self.fusion_network = nn.Sequential(*fusion_layers)

        self.lr = lr
        self.gradient_clip_val = gradient_clip_val
        self.weight_decay = weight_decay
        self.loss = nn.HuberLoss()

        self.train_rmse = torchmetrics.MeanSquaredError(squared=False)
        self.val_rmse = torchmetrics.MeanSquaredError(squared=False)
        self.transformer = None

    def on_train_start(self) -> None:
        super().on_train_start()
        dataloader = self.trainer.train_dataloader

        assert dataloader is not None
        assert isinstance(dataloader.dataset, BuildingImageSequenceDataset)

        self.transformer = dataloader.dataset.image_dataset.building_transformer

        # print("\n=== ACTUAL PARAMETER TRAINING STATUS ===")

        # # Check CNN parameters
        # cnn_frozen = 0
        # cnn_trainable = 0
        # for name, param in self.img_feature_model.cnn.named_parameters():
        #     if param.requires_grad:
        #         cnn_trainable += param.numel()
        #         print(f"CNN TRAINABLE: {name} ({param.numel():,} params)")
        #     else:
        #         cnn_frozen += param.numel()

        # print(f"CNN Summary: {cnn_frozen:,} frozen, {cnn_trainable:,} trainable")

        # # Check LSTM parameters
        # lstm_trainable = 0
        # for name, param in self.img_feature_model.lstm.named_parameters():
        #     if param.requires_grad:
        #         lstm_trainable += param.numel()
        #         print(f"LSTM TRAINABLE: {name} ({param.numel():,} params)")

        # # Check age embedding
        # age_emb_trainable = 0
        # for name, param in self.img_feature_model.age_emb.named_parameters():
        #     if param.requires_grad:
        #         age_emb_trainable += param.numel()
        #         print(f"AGE_EMB TRAINABLE: {name} ({param.numel():,} params)")


    def forward(
        self, batch: BuildingImageSequenceBatch, batch_idx: int
    ) -> torch.Tensor:
        img_batch = batch["image"]
        img_age_batch = batch["img_age_norm"]
        meta_features = batch["building_metadata"]
        lengths = batch["lengths"]

        lstm_out, _ = self.img_feature_model(img_batch, img_age_batch, lengths)
        img_age_emb = self.img_age_embed(
            img_age_batch.unsqueeze(-1)
        )  # (B, S, age_embed_dim)

        lstm_with_ages_out = torch.cat((lstm_out, img_age_emb), dim=-1)
        meta_out = self.meta_model(meta_features)
        self_attended_out = self.self_attention_pooling(lstm_with_ages_out, lengths)
        cross_attended_out = self.cross_attention(lstm_with_ages_out, meta_out, lengths)
        combined_out = torch.cat(
            (self_attended_out, cross_attended_out, meta_out), dim=-1
        )
        combined_out = self.dropout(combined_out)

        out = self.fusion_network(combined_out)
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
            target_years = self.transformer.inverse_scale_age(targets.cpu().numpy())
            pred_years = self.transformer.inverse_scale_age(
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
            target_years = self.transformer.inverse_scale_age(targets.cpu().numpy())
            pred_years = self.transformer.inverse_scale_age(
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
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        return optimizer

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ):
        if gradient_clip_val is None:
            gradient_clip_val = self.gradient_clip_val
        if gradient_clip_algorithm is None:
            gradient_clip_algorithm = "norm"

        self.clip_gradients(
            optimizer,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
        )

    def on_after_backward(self):
        # Simple gradient monitoring
        if self.global_step % 50 == 0:
            total_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), float("inf"))
            self.log("grad_norm", total_norm, on_step=True, prog_bar=False)

            if total_norm > 5.0:
                print(f"large gradient norm: {total_norm:.4f}")


def cli():
    from lightning.pytorch.cli import LightningCLI

    return LightningCLI(
        LightningFusionRegressor,
        BuildingDataModule,
        seed_everything_default=42,
    )


if __name__ == "__main__":
    cli()
