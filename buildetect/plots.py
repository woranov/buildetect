from collections.abc import Collection
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from plotly.colors import unlabel_rgb
from plotly.subplots import make_subplots
from shapely import MultiPolygon, Polygon, wkt

from buildetect.data import DEFAULT_DATASET_DIR


def rgba_change_alpha(rgba_color: str, alpha: float) -> str:
    rgba = unlabel_rgb(rgba_color)
    rgb = list(map(int, rgba[:3]))
    return "rgba({}, {}, {}, {})".format(*rgb, alpha)


def load_building_image(
    dataset_dir: Path, building_id: str, filename: str, buffer_size: int
) -> Image.Image:
    return Image.open(
        dataset_dir / "images" / str(buffer_size) / building_id / filename
    )


def make_building_image_trace(image: Image.Image) -> go.Image:
    return go.Image(z=np.array(image))


def add_first_last_constructed_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        is_last_unconstructed_img=lambda x: x.groupby(["building_id"])[
            "is_constructed"
        ].transform(lambda g: ~g & (g.shift(-1, fill_value=False) != g)),
        is_first_constructed_img=lambda x: x.groupby(["building_id"])[
            "is_constructed"
        ].transform(lambda g: g & (g.shift(1, fill_value=False) != g)),
    )


def make_geometry_outline_traces(
    geometry_wkt: str,
    image: Image.Image,
    buffer_size: int,
    fill_color_rgba: str = "rgba(255, 0, 0, 0.2)",
    outline_width: int = 2,
) -> list[go.Scatter]:
    geom = wkt.loads(geometry_wkt)

    xmin, ymin, xmax, ymax = geom.bounds
    xmin -= buffer_size
    ymin -= buffer_size
    xmax += buffer_size
    ymax += buffer_size

    img_width, img_height = image.size

    def geo_to_pixel(x, y):
        x_px = (x - xmin) / (xmax - xmin) * img_width
        y_px = img_height - (y - ymin) / (ymax - ymin) * img_height
        return x_px, y_px

    if isinstance(geom, MultiPolygon):
        polygons = geom.geoms
    else:
        assert isinstance(geom, Polygon)
        polygons = [geom]

    traces = []
    line_color = rgba_change_alpha(fill_color_rgba, 0.8)

    for poly in polygons:
        # Exterior
        x_ext, y_ext = zip(*[geo_to_pixel(x, y) for x, y in poly.exterior.coords])
        traces.append(
            go.Scatter(
                x=x_ext,
                y=y_ext,
                mode="lines",
                line=dict(color=line_color, width=outline_width),
                fill="toself",
                fillcolor=fill_color_rgba,
                showlegend=False,
            )
        )

        # Interior (holes)
        for interior in poly.interiors:
            x_int, y_int = zip(*[geo_to_pixel(x, y) for x, y in interior.coords])
            traces.append(
                go.Scatter(
                    x=x_int,
                    y=y_int,
                    mode="lines",
                    line=dict(color="white", width=1),
                    fill="toself",
                    fillcolor="rgba(255, 255, 255, 0.2)",
                    showlegend=False,
                )
            )

    return traces


def plot_building_image_grid(
    building_id: str,
    data: pd.DataFrame,
    buffers: Collection[int] = (0, 2, 4),
    start_date: str | None = None,
    end_date: str | None = None,
    fill_color_rgba: str = "rgba(255, 0, 0, 0.2)",
    outline_width: int = 2,
    colorize_last_unconstructed: str | None = "red",
    colorize_first_constructed: str | None = "green",
) -> go.Figure:
    building_img_data = cast(pd.DataFrame, data.xs(building_id, level="building_id"))

    mask = pd.Series(True, index=building_img_data.index)
    if start_date:
        mask &= building_img_data.index.values >= start_date
    if end_date:
        mask &= building_img_data.index.values <= end_date

    building_img_data = building_img_data.loc[mask]
    dates = building_img_data.index.unique().tolist()

    # buffers   _count = len(buffers)

    # rows = buffers_count
    # cols = int(len(building_img_data) / buffers_count)

    fig = make_subplots(
        rows=len(buffers),
        cols=len(dates),
        x_title="Dates",
        y_title="Buffers",
        row_titles=[f"{buffer} m" for buffer in buffers],
        column_titles=dates,
        vertical_spacing=0,
        horizontal_spacing=0.01,
    )

    for row, buffer_size in enumerate(buffers, start=1):
        for col, (_, img_row) in enumerate(building_img_data.iterrows(), start=1):
            img = load_building_image(
                dataset_dir=DEFAULT_DATASET_DIR,
                building_id=building_id,
                filename=img_row["filename"],
                buffer_size=buffer_size,
            )

            fig.add_trace(make_building_image_trace(img), row=row, col=col)

            geometry_traces = make_geometry_outline_traces(
                geometry_wkt=img_row["polygon"],
                image=img,
                buffer_size=buffer_size,
                fill_color_rgba=fill_color_rgba,
                outline_width=outline_width,
            )
            fig.add_traces(
                geometry_traces,
                rows=[row] * len(geometry_traces),
                cols=[col] * len(geometry_traces),
            )

    construction_year = building_img_data["construction_year"].iloc[0]
    fig.update_layout(
        title_text=f"Building {building_id} (construction year: {construction_year})"
    )

    img_date_first_constructed = next(
        (
            d
            for d in building_img_data.loc[
                building_img_data["is_first_constructed_img"]
            ].index.values
        ),
        None,
    )

    img_date_last_unconstructed = next(
        (
            d
            for d in building_img_data.loc[
                building_img_data["is_last_unconstructed_img"]
            ].index.values
        ),
        None,
    )

    for i, ann in enumerate(fig.layout.annotations):  # type: ignore
        date = ann.text
        if date == img_date_last_unconstructed and colorize_last_unconstructed:
            ann.text = f"<b><span style='color: {colorize_last_unconstructed}'>{date}</span></b>"
        elif date == img_date_first_constructed and colorize_first_constructed:
            ann.text = f"<b><span style='color: {colorize_first_constructed}'>{date}</span></b>"

    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)

    return fig


def plot_building_image_latest(
    building_id: str,
    data: pd.DataFrame,
    buffer_size: int = 2,
    fill_color_rgba: str = "rgba(255, 0, 0, 0.2)",
    outline_width: int = 2,
) -> go.Figure:
    building_img_data = cast(
        pd.DataFrame, data.xs(building_id, level="building_id")
    )
    building_img_data = (
        building_img_data
        .sort_values("date", ascending=False)
        .iloc[0]
    )

    img = load_building_image(
        dataset_dir=DEFAULT_DATASET_DIR,
        building_id=building_id,
        filename=building_img_data["filename"],
        buffer_size=buffer_size,
    )

    fig = go.Figure()
    fig.add_trace(make_building_image_trace(img))
    fig.update_layout(
        title_text=f"Building {building_id} (construction year: {building_img_data['construction_year']})",
        showlegend=False,
        xaxis_title=f"date: {building_img_data['date']}",
        yaxis_title=f"buffer size: {buffer_size} m",
    )
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)

    geometry_traces = make_geometry_outline_traces(
        geometry_wkt=building_img_data["polygon"],
        image=img,
        buffer_size=buffer_size,
        fill_color_rgba=fill_color_rgba,
        outline_width=outline_width,
    )
    fig.add_traces(geometry_traces)

    return fig


def plot_building_image_timeline(
    building_id: str,
    data: pd.DataFrame,
    buffer_size: int = 2,
    fill_color_rgba: str = "rgba(255, 0, 0, 0.2)",
    outline_width: int = 2,
) -> go.Figure:
    building_img_data = cast(
        pd.DataFrame, data.xs(building_id, level="building_id")
    )
    building_img_data = building_img_data.sort_values("date")

    images = []
    bounds = []

    for _, row in building_img_data.iterrows():
        img = load_building_image(
            dataset_dir=DEFAULT_DATASET_DIR,
            building_id=building_id,
            filename=row["filename"],
            buffer_size=buffer_size,
        )
        images.append(img)
        bounds.append(img.size)

    max_width, max_height = max(bounds)

    fig = go.Figure(
        frames=[
            go.Frame(
                data=[
                    go.Image(z=np.array(img), hoverinfo="none"),
                    *make_geometry_outline_traces(
                        geometry_wkt=row["polygon"],
                        image=img,
                        buffer_size=buffer_size,
                        fill_color_rgba=fill_color_rgba,
                        outline_width=outline_width,
                    ),
                ],
                name=date,
                layout=go.Layout(
                    xaxis_range=[0, max_width],
                    yaxis_range=[max_height, 0],  # Reversed for image coords
                    xaxis=dict(scaleanchor="y", scaleratio=1),
                    yaxis=dict(scaleanchor="x", scaleratio=1),
                ),
            )
            for img, (_, row), date in zip(
                images, building_img_data.iterrows(), building_img_data.index.values
            )
        ]
    )

    # Add last frame as initial state
    fig.add_trace(go.Image(z=np.array(images[-1]), hoverinfo="none"))
    last_row = building_img_data.iloc[-1]
    geometry_traces = make_geometry_outline_traces(
        geometry_wkt=last_row["polygon"],
        image=images[-1],
        buffer_size=buffer_size,
        fill_color_rgba=fill_color_rgba,
        outline_width=outline_width,
    )
    for trace in geometry_traces:
        fig.add_trace(trace)

    # Configure layout
    fig.update_layout(
        title_text=f"Building {building_id} (construction year: {building_img_data['construction_year'].iloc[0]})",
        showlegend=False,
        # Set initial axes ranges
        xaxis_range=[0, max_width],
        yaxis_range=[max_height, 0],
        xaxis=dict(scaleanchor="y", scaleratio=1),
        yaxis=dict(scaleanchor="x", scaleratio=1),
        sliders=[
            {
                "currentvalue": {"prefix": "Date: "},
                "active": len(images) - 1,
                "steps": [
                    {
                        "label": date,
                        "method": "animate",
                        "args": [
                            [date],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    }
                    for date in building_img_data.index.values
                ],
            }
        ],
    )

    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showticklabels=False, showgrid=False)

    return fig
