import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, NamedTuple, TypedDict, cast

import numpy as np
from label_studio_sdk import LocalFilesImportStorage, Prediction, Task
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

logger = logging.getLogger("labeling")
async_client = AsyncLabelStudio(base_url=LABELSTUDIO_HOST, api_key=LABELSTUDIO_API_KEY)


DEFAULT_PROJECT_NAME = "Image Classification"
DEFAULT_LOCAL_STORAGE_NAME = "Building Images"
DEFAULT_GROUND_TRUTH_PREDICTION_NAME = "dataset_ground_truth"


GLOBAL_REQUEST_OPTIONS: RequestOptions = {
    "max_retries": 5,
    "timeout_in_seconds": 60 * 10,
}


LABEL_CONFIG = """
<View>
    <Text name="building" value="$title" />
    <Choices toName="building" name="contains_deconstructed" choice="single-radio" required="true">
        <Choice value="Contains old deconstructed building" alias="has_unconstructed" hotkey="x"/>
        <Choice value="Does not" alias="no_unconstructed" hotkey="z"/>
    </Choices>
    <Choices toName="building" name="images" value="$images" choice="single" layout="inline" required="true"/>
    <Style>
        .lsf-choices_layout_inline {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
        }
        .ant-checkbox {
            display: none;
        }
        .lsf-choice__checkbox img {
            outline: 0px solid lightgray;
            outline-offset: 2px;
        }
        .lsf-choice__checkbox img[data-pred="ground-truth"] {
            outline: 2px solid blue;
        }
        .lsf-choice__checkbox img[data-pred="prediction"] {
            outline: 2px solid orange;
        }
        .lsf-choice__checkbox img[data-pred="both"] {
            outline: 2px solid green;
        }
        .lsf-choice__checkbox:has(.ant-checkbox-checked) img {
            outline-width: 5px;
        }
        .lsf-choice__checkbox:has(.ant-checkbox-checked) img[data-pred="none"] {
            outline-color: black;
        }
    </Style>
</View>
"""


BUILDING_IMG_TEMPLATE = """
<figure>
    <img src="{src}" alt="{alt}" style="width: {width}; height: auto;" data-pred="{pred}"/>
    <figcaption>{caption}</figcaption>
</figure>
"""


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


def create_single_task(
    eval_result: EvalExportEntryWithImageData,
    base_img_dir: Path,
    image_sizes: dict[str, tuple[int, int]],
) -> BuildingTask:
    building_id = eval_result["building_id"]
    building_construction_year = eval_result["construction_year"]

    def get_img_path(filename: str) -> Path:
        return base_img_dir / building_id / filename

    first_constructed_idx = eval_result.get("true_img_idx")
    pred_img_idx = eval_result.get("pred_img_idx")
    pred_score = eval_result.get("pred_prob")
    biggest_width = image_sizes[building_id][0]

    def get_prediction_kind(idx: int):
        if idx == first_constructed_idx == pred_img_idx:
            return "both"
        elif idx == first_constructed_idx:
            return "ground-truth"
        elif idx == pred_img_idx:
            return "prediction"
        else:
            return "none"

    images = [
        {
            "value": data["date"],
            "html": BUILDING_IMG_TEMPLATE.format(
                src=get_served_url(get_img_path(data["filename"])),
                alt=data["date"],
                caption=(
                    data["date"] + (f" ({pred_score:.2f})" if i == pred_img_idx else "")
                ),
                width=f"{biggest_width}px",
                pred=get_prediction_kind(i),
            ),
            "selected": i == first_constructed_idx,
        }
        for i, data in enumerate(eval_result["image_data"])
    ]

    task_data: BuildingTaskData = {
        "building_id": building_id,
        "construction_year": int(building_construction_year),
        "title": f"Building {building_id} ({building_construction_year})",
        "images": images,
        "ground_truth": eval_result.get("true_img_date"),
        "prediction": eval_result.get("pred_img_date"),
        "prediction_score": eval_result.get("pred_prob"),
        "is_correct": (
            int(is_correct)
            if (is_correct := eval_result.get("is_correct")) is not None
            else None
        ),  # booleans don't work well in frontend filtering
        "offset_img_idx_abs": eval_result.get("offset_img_idx_abs"),
        "error_construction_year_abs": eval_result.get("error_construction_year_abs"),
        "error_first_img_date_abs": eval_result.get("error_first_img_date_abs"),
    }

    preset_labels: PreannotationLabels = {
        "ground_truth": task_data["ground_truth"],
        "contains_deconstructed": False,
    }

    return BuildingTask(task_data=task_data, preset_labels=preset_labels)


async def create_labeling_project(
    name: str = DEFAULT_PROJECT_NAME,
    *,
    img_base_dir: Path,
    local_storage_name: str = DEFAULT_LOCAL_STORAGE_NAME,
    delete_if_exists: bool = False,
) -> int:
    projects = await async_client.projects.list()
    project_id = None

    async for p in projects:
        if p.title == name:
            project_id = p.id
            break

    if project_id and delete_if_exists:
        await async_client.projects.delete(id=project_id)
        project_id = None

    if project_id:
        await async_client.projects.update(
            id=project_id, title=name, label_config=LABEL_CONFIG
        )

    else:
        resp = await async_client.projects.create(title=name, label_config=LABEL_CONFIG)
        assert resp.id is not None
        project_id = resp.id

    local_storage = next(
        (
            local_storage_source
            for local_storage_source in await async_client.import_storage.local.list(
                project=project_id
            )
            if local_storage_source.project == project_id
            and local_storage_source.title == local_storage_name
        ),
        None,
    )
    if not local_storage:
        local_storage = await async_client.import_storage.local.create(
            project=project_id,
            title="Building Images",
            path=img_base_dir.as_posix(),
            regex_filter=r".*\.png",
        )


    return project_id


def create_ground_truth_preannotation(
    task_data: BuildingTask,
    project: ProjectExt,
    name: str = DEFAULT_GROUND_TRUTH_PREDICTION_NAME,
) -> PredictionValue:
    li = project.get_label_interface()

    ground_truth_label = (
        li.get_control("images").label(
            choices=[task_data.preset_labels["ground_truth"]]
        )
        if task_data.preset_labels["ground_truth"] is not None
        else None
    )

    contains_deconstructed_label = (
        li.get_control("contains_deconstructed").label(
            choices=[
                "has_unconstructed"
                if task_data.preset_labels["contains_deconstructed"]
                else "no_unconstructed"
            ]
        )
        if task_data.preset_labels["contains_deconstructed"] is not None
        else None
    )

    return PredictionValue(
        model_version=name,
        score=1.0,
        result=list(filter(None, [ground_truth_label, contains_deconstructed_label])),
    )


def create_model_prediction(
    building_task: BuildingTask,
    project: ProjectExt,
    name: str,
) -> PredictionValue:
    li = project.get_label_interface()

    prediction_label = (
        li.get_control("images").label(choices=[building_task.task_data["prediction"]])
        if building_task.task_data["prediction"] is not None
        else None
    )

    contains_deconstructed_label = (
        li.get_control("contains_deconstructed").label(
            choices=[
                "has_unconstructed"
                if building_task.preset_labels["contains_deconstructed"]
                else "no_unconstructed"
            ]
        )
        if building_task.preset_labels["contains_deconstructed"] is not None
        else None
    )

    return PredictionValue(
        model_version=name,
        score=building_task.task_data["prediction_score"],
        result=list(filter(None, [prediction_label, contains_deconstructed_label])),
    )


def create_all_tasks(
    evaluation: EvaluationExport,
    *,
    base_img_dir: Path,
    image_sizes: dict[str, tuple[int, int]],
) -> list[BuildingTask]:
    eval_results_data = (
        evaluation.building_predictions.replace({np.nan: None})
        .reset_index()
        .to_dict(orient="records")
    )

    img_preds = evaluation.image_predictions
    img_preds = img_preds.rename(
        columns={"img_date": "date", "img_filename": "filename"}
    )[["date", "filename"]]

    for data in eval_results_data:
        data["image_data"] = img_preds.loc[data["building_id"]].to_dict(
            orient="records"
        )

    building_tasks = [
        create_single_task(
            eval_result=data,
            base_img_dir=base_img_dir,
            image_sizes=image_sizes,
        )
        for data in cast(list[EvalExportEntryWithImageData], tqdm(eval_results_data))
    ]

    return building_tasks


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


async def find_local_storage_by_path(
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


async def import_evaluation_results(
    *,
    model_name: str,
    project_name: str = DEFAULT_PROJECT_NAME,
    delete_project_if_exists: bool = False,
    batch_size: int = 5000,
    export_base_dir: Path,
):
    dataset = BuildingImageSequenceDataset.from_image_dataset(
        BuildingImageDataset.load(add_polygon_mask=False)
    )

    project_id = await create_labeling_project(
        name=project_name,
        img_base_dir=dataset.image_dataset.buffer_dir,
        delete_if_exists=delete_project_if_exists,
    )
    project: ProjectExt = await async_client.projects.get(id=project_id)  # type: ignore

    logger.info("loading evaluation results")
    eval_results = EvaluationExport.load(BASE_DIR / "evaluation_results" / model_name)
    logger.info("loading image sizes")
    image_sizes = get_image_sizes(dataset)
    base_img_dir = dataset.image_dataset.buffer_dir

    project_name_slug = project_name.lower().replace(" ", "_")
    tasks_export_dir = export_base_dir / project_name_slug

    logger.info("creating tasks")
    building_tasks = create_all_tasks(
        evaluation=eval_results,
        base_img_dir=base_img_dir,
        image_sizes=image_sizes,
    )

    logger.info("creating ground truth preannotations")
    ground_truth_preannotations = [
        create_ground_truth_preannotation(
            task_data=building_task,
            project=project,
            name=DEFAULT_GROUND_TRUTH_PREDICTION_NAME,
        )
        for building_task in building_tasks
    ]

    logger.info("creating model predictions")
    model_predictions = [
        create_model_prediction(
            building_task=building_task,
            project=project,
            name=model_name,
        )
        for building_task in building_tasks
    ]

    logger.info("serializing tasks for export")
    task_data: list[LabelStudioFileTask] = [
        LabelStudioFileTask(
            id=deterministic_id_from_str(building_task.task_data["building_id"]),
            data=building_task.task_data,
            predictions=[
                ground_truth_preannotations[i],
                model_predictions[i],
            ],
        )
        for i, building_task in enumerate(building_tasks)
    ]

    tasks_export_dir.mkdir(exist_ok=True, parents=True)

    for batch_start in range(0, len(task_data), batch_size):
        batch_end = min(batch_start + batch_size, len(task_data))
        batch_data = task_data[batch_start:batch_end]

        export_path = tasks_export_dir / f"tasks_{batch_start // batch_size}.json"
        with export_path.open("w", encoding="utf-8") as f:
            serialized = []
            for data in batch_data:
                serialized.append(
                    {
                        "id": data.id,
                        "data": data.data,
                        "predictions": [pred.model_dump() for pred in data.predictions],
                    }
                )
            f.write(json.dumps(serialized))

    task_storage = await find_local_storage_by_path(
        project_id, path=tasks_export_dir
    )

    if not task_storage:
        await async_client.import_storage.local.create(
            title=f"{project_name} Tasks",
            project=project_id,
            path=tasks_export_dir.absolute().as_posix(),
            regex_filter=r".*\.json",
            request_options=GLOBAL_REQUEST_OPTIONS,
        )
        task_storage = await find_local_storage_by_path(
            project_id, path=tasks_export_dir
        )
        assert task_storage is not None

    assert task_storage.id is not None
    try:
        await async_client.import_storage.local.sync(
            id=task_storage.id,
            request_options=GLOBAL_REQUEST_OPTIONS,
        )
    except TimeoutError:
        logger.info("task storage sync timed out. this is normal for large imports")


async def async_main(
        *,
    project_name: str,
    model_name: str,
    delete_project_if_exists: bool = False,
    batch_size: int = 5000,
    export_base_dir: Path = BASE_DIR / "label_tasks"
):
    await import_evaluation_results(
        model_name=model_name,
        project_name=project_name,
        delete_project_if_exists=delete_project_if_exists,
        batch_size=batch_size,
        export_base_dir=export_base_dir,
    )


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Import evaluation results into Label Studio"
    )
    parser.add_argument("--project-name", type=str, default=DEFAULT_PROJECT_NAME)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--delete-project-if-exists", action="store_true")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--export-base-dir", type=Path, default=BASE_DIR / "label_tasks")

    args = parser.parse_args()

    asyncio.run(
        async_main(
            project_name=args.project_name,
            model_name=args.model_name,
            delete_project_if_exists=args.delete_project_if_exists,
            batch_size=args.batch_size,
            export_base_dir=args.export_base_dir,
        )
    )

    return 0

if __name__ == "__main__":
    exit(main())
