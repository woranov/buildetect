import logging
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent


def configure_logging(
    level: int = logging.INFO, format_string: str | None = None
) -> None:
    if format_string is None:
        format_string = "%(asctime)s %(name)s %(levelname)s: %(message)s"

    logging.basicConfig(
        level=level,
        format=format_string,
        datefmt="%Y-%m-%d %H:%M:%S",
    )


configure_logging()
