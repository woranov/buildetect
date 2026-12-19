import asyncio
import json
import logging
from pathlib import Path
from typing import cast

import numpy as np
from httpx import TimeoutException
from label_studio_sdk.client import AsyncLabelStudio
from label_studio_sdk.core import RequestOptions
from label_studio_sdk.label_interface.objects import PredictionValue
from label_studio_sdk.projects.client_ext import ProjectExt
from tqdm.auto import tqdm

from buildetect import BASE_DIR
from buildetect.data import (
    BuildingImageDataset,
    BuildingImageSequenceDataset,
)
from buildetect.evaluation.classifier_evaluation import EvaluationExport
from buildetect.label_studio.core import (
    BuildingTask,
    BuildingTaskData,
    EvalExportEntryWithImageData,
    LabelStudioFileTask,
    PreannotationLabels,
    deterministic_id_from_str,
    find_local_export_storage_by_path,
    find_local_import_storage_by_path,
    get_image_sizes,
    get_served_url,
)
from buildetect.label_studio.settings import LABELSTUDIO_API_KEY, LABELSTUDIO_HOST

logger = logging.getLogger(__name__ if __name__ != "__main__" else __package__)
async_client = AsyncLabelStudio(base_url=LABELSTUDIO_HOST, api_key=LABELSTUDIO_API_KEY)


DEFAULT_LABEL_DATA_BASE_DIR = BASE_DIR / "label_data"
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
            "selected": i == (pred_img_idx if pred_img_idx is not None else first_constructed_idx),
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

    by_building = img_preds.groupby(level="building_id", sort=False)
    for data in eval_results_data:
        data["image_data"] = by_building.get_group(data["building_id"]).to_dict(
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
    tasks_export_dir = export_base_dir / project_name_slug / "tasks"
    tasks_annotations_export_dir = export_base_dir / project_name_slug / "exports"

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

    task_storage = await find_local_import_storage_by_path(
        project_id, path=tasks_export_dir
    )

    if not task_storage:
        logger.info("creating tasks import storage")
        await async_client.import_storage.local.create(
            title=f"{project_name} Tasks",
            project=project_id,
            path=tasks_export_dir.absolute().as_posix(),
            regex_filter=r".*\.json",
            request_options=GLOBAL_REQUEST_OPTIONS,
        )
        task_storage = await find_local_import_storage_by_path(
            project_id, path=tasks_export_dir
        )
        assert task_storage is not None

    assert task_storage.id is not None

    tasks_annotations_export_dir.mkdir(exist_ok=True, parents=True)

    annotations_storage = await find_local_export_storage_by_path(
        project_id, path=tasks_annotations_export_dir
    )
    if not annotations_storage:
        logger.info("creating annotations export storage")
        annotations_storage = await async_client.export_storage.local.create(
            title=f"{project_name} Annotations",
            project=project_id,
            path=tasks_annotations_export_dir.absolute().as_posix(),
            request_options=GLOBAL_REQUEST_OPTIONS,
        )

    try:
        await async_client.import_storage.local.sync(
            id=task_storage.id,
            request_options=GLOBAL_REQUEST_OPTIONS,
        )
    except TimeoutException:
        logger.info("task storage sync timed out. this is normal for large imports")


async def async_main(
    *,
    project_name: str,
    model_name: str,
    delete_project_if_exists: bool = False,
    batch_size: int = 5000,
    export_base_dir: Path = DEFAULT_LABEL_DATA_BASE_DIR,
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
    parser.add_argument(
        "--export-base-dir", type=Path, default=DEFAULT_LABEL_DATA_BASE_DIR
    )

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
