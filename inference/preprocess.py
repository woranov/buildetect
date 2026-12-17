import functools
from io import BytesIO
from typing import TypedDict

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from matplotlib.path import Path as GeoPath
from PIL import Image
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon
from torch.nn.utils.rnn import pad_sequence

YEAR_NORM_MIN = 1900
YEAR_NORM_MAX = 2050

DATE_VALID_MONTH_DAY_REPLACEMENT = "01-01"


def scale_year(year):
    return (year - YEAR_NORM_MIN) / (YEAR_NORM_MAX - YEAR_NORM_MIN)


def inverse_scale_year(scaled_year):
    return int(scaled_year * (YEAR_NORM_MAX - YEAR_NORM_MIN) + YEAR_NORM_MIN)


def parse_date_str(filename: str) -> str:
    _, _, date = filename.rpartition("_")
    date, _, _ = date.rpartition(".")

    if "." in date:  # german date format
        date = "-".join(date.split(".")[::-1])

    return date


def to_valid_date_str(
    date_str: str, replacement: str = DATE_VALID_MONTH_DAY_REPLACEMENT
) -> str:
    if date_str.endswith("-00-00"):
        return date_str.replace("-00-00", f"-{replacement}")

    if date_str.endswith("-00"):  # just the day missing
        return date_str[:-2] + "01"

    return date_str


def to_date(
    date_str: str, replacement: str = DATE_VALID_MONTH_DAY_REPLACEMENT
) -> pd.Timestamp:
    valid_date_str = to_valid_date_str(date_str, replacement)
    return pd.to_datetime(valid_date_str)


def geo_to_pixel(
    x: float,
    y: float,
    bounds_xmin: float,
    bounds_ymin: float,
    bounds_xmax: float,
    bounds_ymax: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float]:
    x_px = (x - bounds_xmin) / (bounds_xmax - bounds_xmin) * image_width
    y_px = image_height - (y - bounds_ymin) / (bounds_ymax - bounds_ymin) * image_height
    return x_px, y_px


def add_polygon_mask_to_img(
    rgb_image: Image.Image,
    geometry_wkt: str,
    buffer_size: int = 0,
) -> Image.Image:
    rgb_array = np.array(rgb_image)

    if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
        raise ValueError("rgb_image must be an RGB PIL Image")

    image_height, image_width = rgb_array.shape[:2]
    geom = wkt.loads(geometry_wkt)

    bounds_xmin, bounds_ymin, bounds_xmax, bounds_ymax = geom.bounds
    bounds_xmin -= buffer_size
    bounds_ymin -= buffer_size
    bounds_xmax += buffer_size
    bounds_ymax += buffer_size
    to_pixel = functools.partial(
        geo_to_pixel,
        bounds_xmin=bounds_xmin,
        bounds_ymin=bounds_ymin,
        bounds_xmax=bounds_xmax,
        bounds_ymax=bounds_ymax,
        image_width=image_width,
        image_height=image_height,
    )

    y_coords, x_coords = np.mgrid[0:image_height, 0:image_width]
    points = np.column_stack((x_coords.ravel(), y_coords.ravel()))

    alpha_channel = np.zeros((image_height, image_width), dtype=np.uint8)

    if isinstance(geom, MultiPolygon):
        polygons = geom.geoms
    else:
        assert isinstance(geom, Polygon)
        polygons = [geom]

    for poly in polygons:
        exterior_coords = np.array([to_pixel(x, y) for x, y in poly.exterior.coords])
        exterior_path = GeoPath(exterior_coords)

        exterior_mask = exterior_path.contains_points(points).reshape(
            image_height, image_width
        )

        alpha_channel[exterior_mask] = 255

        # subtract holes (interior rings)
        for interior in poly.interiors:
            interior_coords = np.array([to_pixel(x, y) for x, y in interior.coords])
            interior_path = GeoPath(interior_coords)
            interior_mask = interior_path.contains_points(points).reshape(
                image_height, image_width
            )
            alpha_channel[interior_mask] = 0

    rgba_array = np.concatenate([rgb_array, alpha_channel[..., np.newaxis]], axis=2)

    return Image.fromarray(rgba_array, mode="RGBA")


class PredictInputBatch(TypedDict):
    images: torch.Tensor
    img_ages: torch.Tensor
    lengths: torch.Tensor
    data: list[pd.DataFrame]


def preprocess_batch(
    data: pd.DataFrame, *, image_size: tuple[int, int] = (224, 224), input_channels: int = 4
) -> PredictInputBatch:
    transform = T.Compose([
        T.Resize(image_size),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406, 0.5][:input_channels],
            std=[0.229, 0.224, 0.225, 0.5][:input_channels],
        ),
    ])
    imgs_batch = []
    img_ages_batch = []
    lengths = []
    metadata = []

    data = data.reset_index(drop=True)
    if "building_id" in data.columns:
        groups = data.groupby("building_id", sort=False, dropna=False)
    else:
        groups = [(None, data)]

    for _, group in groups:
        buffer_size = group.get("buffer_size", pd.Series([4])).iloc[0]

        if "image_date" in group:
            dates = group["image_date"].map(to_date)
        else:
            dates = group["filename"].map(lambda filename: to_date(parse_date_str(filename)))
        dates = dates.sort_values(kind="stable")
        group = group.loc[dates.index]

        images = group["image"].map(lambda x: Image.open(BytesIO(x)).convert("RGB"))
        if input_channels == 4:
            if "geometry" not in group or pd.isna(group["geometry"].iloc[0]):
                raise ValueError("Four-channel inference requires a geometry column")
            geometry = group["geometry"].iloc[0]
            images = images.map(lambda x: add_polygon_mask_to_img(x, geometry, buffer_size))
        images = [transform(img) for img in images]
        images = torch.stack(images)

        imag_ages_normalized = [
            scale_year(
                img_date.year
                + (img_date - img_date.replace(day=1, month=1)).days / 365.25
            )
            for img_date in dates
        ]

        imgs_batch.append(images)
        img_ages_batch.append(torch.tensor(imag_ages_normalized, dtype=torch.float32))
        lengths.append(len(imag_ages_normalized))
        metadata.append(group)

    padded_images = pad_sequence(
        imgs_batch,
        batch_first=True,
        padding_value=0.0,
    )

    padded_img_ages = pad_sequence(
        img_ages_batch,
        batch_first=True,
        padding_value=0.0,
    )

    batch = PredictInputBatch(
        images=padded_images,
        img_ages=padded_img_ages,
        lengths=torch.tensor(lengths, dtype=torch.int64),
        data=metadata,
    )

    return batch


def demo_input():
    from buildetect import data
    from buildetect.data import BuildingImageSequenceBatch

    ds = data.BuildingImageSequenceDataset.from_image_dataset(
        data.BuildingImageDataset.load(add_polygon_mask=False)
    )

    dl = data.make_dataloader(
        ds,
        batch_size=3,
    )

    batch: BuildingImageSequenceBatch = next(iter(dl))

    data = []

    for idx in range(len(batch["building_id"])):
        building_id = batch["building_id"][idx]
        geometry = batch["polygon"][idx]
        buffer_size = batch["buffer_size"][idx]

        fns = batch["filename"][idx]
        for fn in fns:
            img_path = ds.image_dataset.buffer_dir / building_id / fn
            img_bytes = img_path.read_bytes()

            data.append(
                {
                    "building_id": building_id,
                    "image": img_bytes,
                    "filename": fn,
                    "buffer_size": buffer_size,
                    "geometry": geometry,
                }
            )

    return pd.DataFrame(data)
