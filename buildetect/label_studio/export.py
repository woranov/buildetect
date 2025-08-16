import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
from label_studio_sdk.client import AsyncLabelStudio
from tqdm.contrib.concurrent import thread_map

from buildetect.label_studio.core import (
    GLOBAL_REQUEST_OPTIONS,
    BuildingTaskData,
    get_project_by_name,
)
from buildetect.label_studio.settings import LABELSTUDIO_API_KEY, LABELSTUDIO_HOST

logger = logging.getLogger(__name__ if __name__ != "__main__" else __package__)
async_client = AsyncLabelStudio(base_url=LABELSTUDIO_HOST, api_key=LABELSTUDIO_API_KEY)


class AnnotationExportEntry(TypedDict):
    """Dict mapping of Label Studio's annotation export"""

    id: str
    type: str
    value: dict[str, Any]
    origin: str
    to_name: str
    from_name: str


class AnnotationExportTask(TypedDict):
    id: int
    data: BuildingTaskData


class AnnotationExport(TypedDict):
    """Dict mapping of Label Studio's annotation export"""

    id: str
    result: list[AnnotationExportEntry]
    created_username: str
    created_ago: str
    completed_by: dict[str, Any]
    task: AnnotationExportTask


class BuildingImagesAnnotation(TypedDict):
    building_id: str
    first_construction_date: str
    series_contains_deconstructed_building: bool
    source: str


def process_annotation_export(path: Path) -> BuildingImagesAnnotation:
    with open(path, encoding="utf-8") as f:
        annotation: AnnotationExport = json.load(f)

    found_date_annotation: str | None = None
    found_deconstructed_annotation: bool | None = None

    for entry in annotation["result"]:
        if entry["from_name"] == "images":
            found_date_annotation = entry["value"]["choices"][0]
        elif entry["from_name"] == "contains_deconstructed":
            found_deconstructed_annotation = (
                entry["value"]["choices"][0] == "has_unconstructed"
            )

    if found_date_annotation is None:
        raise ValueError(
            f"Annotation {annotation['id']} does not contain a date annotation."
        )
    if found_deconstructed_annotation is None:
        raise ValueError(
            f"Annotation {annotation['id']} does not contain a deconstructed annotation."
        )

    return BuildingImagesAnnotation(
        building_id=annotation["task"]["data"]["building_id"],
        first_construction_date=found_date_annotation,
        series_contains_deconstructed_building=found_deconstructed_annotation,
        source=str(path),
    )


async def async_main(project_name: str, skip_sync: bool = False) -> int:
    project = await get_project_by_name(project_name)
    if not project or project.id is None:
        logger.error(f"Project '{project_name}' not found.")
        return 1

    export_storages = await async_client.export_storage.local.list(
        project=project.id,
        request_options=GLOBAL_REQUEST_OPTIONS,
    )

    if not export_storages:
        logger.error(f"No export storages found for project '{project_name}'.")
        return 1

    export_storage = export_storages[0]

    if export_storage.id is None:
        logger.error(f"Export storage '{export_storage.title}' has no id.")
        return 1

    if export_storage.path is None:
        logger.error(f"Export storage '{export_storage.title}' has no path.")
        return 1

    last_sync = export_storage.last_sync
    now = datetime.now(timezone.utc)  # noqa: UP017

    if (
        last_sync is None
        or (now - last_sync).total_seconds() > 60 * 5
        and not skip_sync
    ):
        logger.info("Syncing export storage...")
        try:
            await async_client.export_storage.local.sync(
                export_storage.id,
                request_options=GLOBAL_REQUEST_OPTIONS,
            )
        except TimeoutError:
            logger.error(
                "Timeout while syncing export storage. Rerun once sync is complete"
            )
            return 1

    elif last_sync is None and skip_sync:
        logger.error("Export storage has never been synced.")
        return 1

    path = Path(export_storage.path)
    paths = list(path.iterdir())

    annotations = thread_map(process_annotation_export, paths, max_workers=8)

    df = pd.DataFrame(annotations)

    dup = df.duplicated(subset=["building_id"], keep=False)
    if dup.any():
        logger.warning(
            "Found duplicate building ids in annotations (possibly due to duplicate tasks)."
        )

    df = df.drop_duplicates(subset=["building_id"])

    df.to_csv(path.parent / "annotations.csv", index=False)

    return 0


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Export annotations from Label Studio project."
    )
    parser.add_argument(
        "--project-name",
        type=str,
        required=True,
        help="Name of the Label Studio project",
    )
    parser.add_argument(
        "--skip-sync", action="store_true", help="Skip syncing export storage"
    )

    args = parser.parse_args()

    return asyncio.run(async_main(args.project_name, skip_sync=args.skip_sync))


if __name__ == "__main__":
    exit(main())
