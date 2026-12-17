import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm.contrib.concurrent import thread_map

from buildetect.label_studio.provenance import ACCEPTED, DIRECT, evidence

logger = logging.getLogger(__name__ if __name__ != "__main__" else __package__)


def process_annotation_export(path: Path) -> dict:
    annotation = json.loads(path.read_bytes())
    row = evidence(annotation, annotation["task"])
    row["source"] = str(path)
    return row


def write_exports(path: Path) -> None:
    files = sorted(
        p for p in path.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    if not files:
        logger.info("No exported annotations in %s", path)
        return
    df = pd.DataFrame(thread_map(process_annotation_export, files, max_workers=8))
    # Preserve all submissions, including skipped tasks and conflicting dates.
    df.to_csv(path.parent / "annotation_provenance.csv", index=False)
    # Keep a one-row-per-building compatibility export for viewing. Do not let
    # filesystem order select a copied prediction over an individual submission.
    entries = df[df.review_kind != "skipped"].copy()
    if entries.building_id.duplicated().any():
        logger.warning(
            "Multiple annotations per building. See annotation_provenance.csv for all records."
        )
    entries["_priority"] = entries.review_kind.map({DIRECT: 0, ACCEPTED: 1}).fillna(2)
    entries = entries.sort_values(
        ["_priority", "created_at", "annotation_id"], ascending=[True, False, False]
    )
    entries.drop_duplicates("building_id").drop(columns="_priority").to_csv(
        path.parent / "annotations.csv", index=False
    )


async def async_main(project_name: str, skip_sync: bool = False) -> int:
    from buildetect.label_studio.core import (
        GLOBAL_REQUEST_OPTIONS,
        async_client,
        get_project_by_name,
    )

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

    if not skip_sync and (
        last_sync is None or (now - last_sync).total_seconds() > 60 * 5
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

    write_exports(Path(export_storage.path))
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
