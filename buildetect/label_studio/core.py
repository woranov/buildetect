import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, NamedTuple, TypedDict, cast

import numpy as np
from label_studio_sdk import (
    LocalFilesExportStorage,
    LocalFilesImportStorage,
    Prediction,
    Project,
    Task,
)
from label_studio_sdk.client import AsyncLabelStudio
from label_studio_sdk.core import RequestOptions
from label_studio_sdk.core.jsonable_encoder import jsonable_encoder
from label_studio_sdk.label_interface.objects import PredictionValue
from label_studio_sdk.projects.client_ext import ProjectExt
from PIL import Image
from tqdm.auto import tqdm

from buildetect import BASE_DIR
from buildetect.data import (
    BuildingImageDataset,
    BuildingImageSequenceDataset,
)
from buildetect.evaluation.classifier_evaluation import EvaluationExport
from buildetect.label_studio.settings import LABELSTUDIO_API_KEY, LABELSTUDIO_HOST

logger = logging.getLogger(__name__ if __name__ != "__main__" else __package__)
async_client = AsyncLabelStudio(base_url=LABELSTUDIO_HOST, api_key=LABELSTUDIO_API_KEY)

GLOBAL_REQUEST_OPTIONS: RequestOptions = {
    "max_retries": 5,
    "timeout_in_seconds": 60 * 10,
}


def deterministic_id_from_str(name: str) -> int:
    return int(
        hashlib.sha256(name.encode("utf-8"), usedforsecurity=False).hexdigest(), 16
    ) % (10**7)


def get_served_url(img_path: Path) -> str:
    base_serve_path_s = os.environ.get("LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT")
    base_serve_path = Path(base_serve_path_s) if base_serve_path_s else BASE_DIR

    relative_path = img_path.relative_to(base_serve_path)

    return f"/data/local-files/?d={relative_path.as_posix()}"


class BuildingTaskData(TypedDict):
    """Payload to be sent to Label Studio"""

    building_id: str
    construction_year: int
    title: str
    images: list[dict[str, Any]]
    ground_truth: str | None
    prediction: str | None
    prediction_score: float | None
    is_correct: int | None
    offset_img_idx_abs: float | None
    error_construction_year_abs: float | None
    error_first_img_date_abs: float | None


class PreannotationLabels(TypedDict):
    """Labels to be used for preannotating (ground truth 'prediction')"""

    ground_truth: str | None
    contains_deconstructed: bool | None


class EvalExportEntry(TypedDict):
    """Dict mapping of EvaluationExport's `building_predictions` DataFrame"""

    model: str
    building_id: str
    construction_year: int
    true_img_date: str | None
    pred_img_date: str | None
    true_img_idx: float | None
    pred_img_idx: float | None
    pred_prob: float | None
    is_correct: bool
    offset_img_idx: float | None
    offset_img_idx_abs: float | None
    construction_year_as_date: str
    error_construction_year: float | None
    error_construction_year_abs: float | None
    error_first_img_date: float | None
    error_first_img_date_abs: float | None


class ImageData(TypedDict):
    date: str
    filename: str


class EvalExportEntryWithImageData(EvalExportEntry):
    image_data: list[ImageData]


class BuildingTask(NamedTuple):
    task_data: BuildingTaskData
    preset_labels: PreannotationLabels
    prediction: dict[str, float] | None = None
    eval_result: EvalExportEntry | None = None


class LabelStudioFileTask(NamedTuple):
    """Payload to be used for importing tasks via locally stored json"""

    id: int
    data: BuildingTaskData
    predictions: list[PredictionValue]


def get_image_sizes(
    dataset: BuildingImageSequenceDataset,
) -> dict[str, tuple[int, int]]:
    def gen():
        for building_id in dataset._building_ids:
            building_imgs = dataset.image_metadata.xs(
                building_id, level="building_id", drop_level=False
            )
            # assumption: last image always has highest resolution
            img_filename = building_imgs.sort_index().iloc[-1]["filename"]
            img = Image.open(
                dataset.image_dataset.buffer_dir / building_id / img_filename
            )
            yield building_id, img.size

    return dict(gen())


async def get_project_by_name(
    project_name: str,
) -> Project | None:
    projects = await async_client.projects.list(
        request_options=GLOBAL_REQUEST_OPTIONS,
    )
    async for project in projects:
        project = cast(Project, project)
        if project.title == project_name:
            return project

    return None


async def get_existing_tasks(project_id: int) -> list[Task]:
    existing_tasks: list[Task] = [
        task
        async for task in await async_client.tasks.list(
            project=project_id, page_size=10_000, request_options=GLOBAL_REQUEST_OPTIONS
        )
    ]
    return existing_tasks


async def get_existing_predictions(project_id: int) -> list[Prediction]:
    return await async_client.predictions.list(
        project=project_id, request_options=GLOBAL_REQUEST_OPTIONS
    )


async def delete_all_predictions(project_id: int, model_version: str) -> dict[str, Any]:
    resp = await async_client._client_wrapper.httpx_client.request(
        f"api/projects/{jsonable_encoder(project_id)}/model-versions",
        method="DELETE",
        json={"model_version": model_version},
        headers={
            "content-type": "application/json",
        },
        request_options=GLOBAL_REQUEST_OPTIONS,
    )
    return resp.json()


class TaskPrediction(NamedTuple):
    task: int
    prediction: PredictionValue


async def import_predictions(
    project_id: int, *, predictions: list[TaskPrediction]
) -> dict[str, Any]:
    resp = await async_client._client_wrapper.httpx_client.request(
        f"api/projects/{jsonable_encoder(project_id)}/import/predictions",
        method="POST",
        json=[
            {"task": task_pred.task, **task_pred.prediction.model_dump()}
            for task_pred in predictions
        ],
        headers={
            "content-type": "application/json",
        },
        request_options=GLOBAL_REQUEST_OPTIONS,
    )

    return resp.json()


async def find_local_import_storage_by_path(
    project_id: int, *, path: Path
) -> LocalFilesImportStorage | None:
    storage_syncs = await async_client.import_storage.local.list(
        project=project_id,
        request_options=GLOBAL_REQUEST_OPTIONS,
    )
    return next(
        (
            storage
            for storage in storage_syncs
            if path.absolute().as_posix() == storage.path
        ),
        None,
    )


async def find_local_export_storage_by_path(
    project_id: int, *, path: Path
) -> LocalFilesExportStorage | None:
    storage_syncs = await async_client.export_storage.local.list(
        project=project_id,
        request_options=GLOBAL_REQUEST_OPTIONS,
    )
    return next(
        (
            storage
            for storage in storage_syncs
            if path.absolute().as_posix() == storage.path
        ),
        None,
    )
