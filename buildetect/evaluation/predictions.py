"""Score frame and building predictions from the same first-positive indices."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESHOLD = 0.5


def read_split_manifest(path: Path) -> dict[str, list[str]]:
    assignments = pd.read_csv(path, dtype="string")[["building_id", "split"]]
    if assignments.isna().any().any() or assignments["building_id"].duplicated().any():
        raise ValueError("The split manifest must assign each building exactly once.")
    if not assignments["split"].isin({"train", "validation", "test"}).all():
        raise ValueError("Split names must be train, validation, or test.")
    return assignments.groupby("split")["building_id"].apply(list).to_dict()


def normalized_dates(dates: pd.Series) -> pd.Series:
    dates = dates.astype("string")
    dates = dates.str.replace(r"-00-00$", "-07-02", regex=True)
    dates = dates.str.replace(r"-00$", "-01", regex=True)
    return pd.to_datetime(dates, format="%Y-%m-%d")


def contradicted_years(
    years: pd.Series, first_photos: pd.Series, review_dates: pd.Series
) -> pd.Index:
    """Building IDs whose reviewed onset contradicts the independent year.

    All inputs are indexed by building ID. A matching first photo can be many
    years newer than the building. A change within the recorded year still
    leaves an independent year reference.
    """
    dates = review_dates.dropna().astype("string")
    original = first_photos.reindex(dates.index).fillna("never")
    different = dates.ne(original)
    year = pd.to_numeric(dates.str[:4], errors="coerce")
    conflicts = different & (year.isna() | year.ne(years.reindex(dates.index)))
    return dates.index[conflicts.fillna(False)].unique()


def score_predictions(
    frames: pd.DataFrame,
    *,
    threshold: float = THRESHOLD,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    if frames.empty:
        raise ValueError("Cannot score an empty set of frame predictions.")
    if not 0.0 < threshold < 1.0:
        raise ValueError("The decision threshold must be between 0 and 1.")
    if not frames["pred_prob"].between(0, 1).all():
        raise ValueError("Every frame must have a finite probability in [0, 1].")
    if not frames["is_constructed"].isin([True, False]).all():
        raise ValueError("Every frame must have a binary reference label.")
    if frames.duplicated(["building_id", "img_date"]).any():
        raise ValueError("Frame dates must be unique within each building.")

    frames = frames.sort_values(["building_id", "img_date"], kind="stable").copy()
    if "construction_year_eligible" not in frames:
        frames["construction_year_eligible"] = True
    eligible = frames["construction_year_eligible"]
    if not pd.api.types.is_bool_dtype(eligible) or eligible.isna().any():
        raise ValueError("Expected a boolean construction_year_eligible flag")
    if eligible.groupby(frames.building_id).nunique().gt(1).any():
        raise ValueError("Inconsistent construction year eligibility within a building")
    frames["img_idx"] = frames.groupby("building_id", sort=False).cumcount()
    truth = frames["is_constructed"].astype(bool)
    pred = frames["pred_prob"].gt(threshold)
    buildings = (
        frames.drop_duplicates("building_id")
        .set_index("building_id")[["construction_year", "construction_year_eligible"]]
        .copy()
    )
    first_true = (
        frames.loc[truth].drop_duplicates("building_id").set_index("building_id")
    )
    first_pred = (
        frames.loc[pred].drop_duplicates("building_id").set_index("building_id")
    )
    buildings["true_img_date"] = normalized_dates(first_true["img_date"])
    buildings["pred_img_date"] = normalized_dates(first_pred["img_date"])
    buildings["true_img_idx"] = first_true["img_idx"].astype("Int64")
    buildings["pred_img_idx"] = first_pred["img_idx"].astype("Int64")
    buildings["pred_prob"] = first_pred["pred_prob"]

    no_event = buildings["true_img_idx"].isna() & buildings["pred_img_idx"].isna()
    buildings["offset_img_idx"] = buildings["pred_img_idx"] - buildings["true_img_idx"]
    buildings["offset_img_idx_abs"] = buildings["offset_img_idx"].abs()
    buildings["is_correct"] = (
        buildings["offset_img_idx_abs"].eq(0).fillna(False) | no_event
    )
    within_one = buildings["offset_img_idx_abs"].le(1).fillna(False) | no_event
    buildings["construction_year_as_date"] = pd.to_datetime(
        buildings["construction_year"].astype("Int64").astype("string") + "-07-02"
    )
    eligible = buildings["construction_year_eligible"]
    buildings["error_construction_year"] = (
        buildings["construction_year_as_date"].where(eligible)
        - buildings["pred_img_date"]
    )
    buildings["error_construction_year_abs"] = buildings[
        "error_construction_year"
    ].abs()
    buildings["error_first_img_date"] = (
        buildings["true_img_date"] - buildings["pred_img_date"]
    )
    buildings["error_first_img_date_abs"] = buildings["error_first_img_date"].abs()

    image_year_error = (
        buildings["pred_img_date"].dt.year - buildings["true_img_date"].dt.year
    )
    construction_year_error = buildings["pred_img_date"].dt.year - buildings[
        "construction_year"
    ].where(eligible)
    construction_year_error_1955 = construction_year_error.loc[
        buildings["construction_year"].ge(1955)
    ]
    scores = {
        "building_count": len(buildings),
        "construction_year_excluded_count": int((~eligible).sum()),
        "image_count": len(frames),
        "first_construction_index_accuracy": float(buildings["is_correct"].mean()),
        "first_construction_index_off_by_one_accuracy": float(within_one.mean()),
        "first_construction_index_offset": float(
            buildings["offset_img_idx_abs"].dropna().astype(float).mean()
        ),
        "binary_accuracy": accuracy_score(truth, pred),
        "binary_accuracy_macro": balanced_accuracy_score(truth, pred),
        "binary_precision": precision_score(truth, pred, zero_division=0),
        "binary_recall": recall_score(truth, pred, zero_division=0),
        "binary_f1score": f1_score(truth, pred, zero_division=0),
        "binary_f1_macro": f1_score(
            truth, pred, labels=[False, True], average="macro", zero_division=0
        ),
        "binary_mcc": matthews_corrcoef(truth, pred),
        "binary_auroc": roc_auc_score(truth, frames["pred_prob"])
        if truth.nunique() == 2
        else float("nan"),
    }
    for name, errors in (
        ("first_construction_date_rmse", image_year_error),
        ("construction_year_rmse", construction_year_error),
        ("construction_year_rmse_1955_plus", construction_year_error_1955),
    ):
        scores[name] = (
            float(np.sqrt(errors.pow(2).mean()))
            if errors.notna().any()
            else float("nan")
        )
        scores[f"{name}_count"] = int(errors.count())
    return scores, buildings.reset_index()
