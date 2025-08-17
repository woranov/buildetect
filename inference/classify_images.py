import logging
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime
import pandas as pd
import torch
from torch.nn.utils.rnn import unpad_sequence

import preprocess  # isort: skip


PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]


def model_fn(model_dir: str | None = None) -> onnxruntime.InferenceSession:
    path = Path(model_dir or ".") / "sample-model.onnx"
    return onnxruntime.InferenceSession(path, providers=PROVIDERS)


def predict_fn(data: pd.DataFrame, model: onnxruntime.InferenceSession) -> pd.DataFrame:
    batch = preprocess.preprocess_batch(data)
    outputs = model.run(
        output_names=["logits"],
        input_feed={
            "images": batch["images"].numpy(),
            "img_ages": batch["img_ages"].numpy(),
            "lengths": batch["lengths"].numpy(),
        },
    )

    logits = torch.tensor(outputs[0]).squeeze()
    probabilities = torch.sigmoid(logits)

    probabilities = unpad_sequence(
        probabilities,
        lengths=batch["lengths"],
        batch_first=True,
    )
    probabilities = np.concat([probs.numpy() for probs in probabilities])

    data = pd.concat(
        [
            data.drop(columns=["image"]),
            pd.DataFrame({"probabilities": probabilities}),
        ],
        axis=1,
    )

    return data


def input_fn(request_body: bytes, request_content_type: str) -> pd.DataFrame:
    logger = logging.getLogger(__name__)

    if request_content_type == "application/json+feather":
        logger.info(f"Received: application/json+feather with {request_body}")

        # TODO: replace with actual feather file retrieval logic
        # feather_url = json.loads(request_body)[0]
        # feather_body = asyncio.run(get_feather_file(feather_url))

        feather_body = request_body

        df = pd.read_feather(BytesIO(feather_body))
        if "valid_image" in df.columns:
            df = df[df["valid_image"]]

        if len(df) == 0:
            raise Exception("No data")

        df = df[pd.notna(df["image"])]

        def raise_missing_col(col):
            raise ValueError(f"Missing required column: {col}")

        for required_col in ["image", "geometry"]:
            if required_col not in df.columns:
                raise_missing_col(required_col)

        # no building_id -> assume single building
        # if "building_id" not in df.columns and "site_id" not in df.columns:
        #     raise_missing_col("building_id")

        if "buffer_size" not in df.columns:
            df["buffer_size"] = 4
            logger.warning("No 'buffer_size' column found. Defaulting to 4.")

        if "filename" not in df.columns and "image_date" not in df.columns:
            raise_missing_col("filename or image_date")

        return df

    raise ValueError(f"Content type {request_content_type} is not supported.")


def output_fn(predictions: pd.DataFrame, content_type: str) -> bytes:
    if content_type == "application/json":
        return predictions.to_json(orient="records").encode("utf-8")
    elif content_type == "text/csv":
        return predictions.to_csv(index=False).encode("utf-8")
    else:
        raise ValueError(f"Content type {content_type} is not supported.")


def demo_predict():
    # simulate prediction pipeline

    input_data = preprocess.demo_input()
    feather_buf = BytesIO()
    input_data.to_feather(feather_buf)
    input_feather_bytes = feather_buf.getvalue()

    model = model_fn()
    df = input_fn(input_feather_bytes, "application/json+feather")
    preds = predict_fn(df, model)
    out = output_fn(preds, "application/json")
    return preds, out


if __name__ == "__main__":
    # python -i -m inference.classify_images
    res, res_bytes = demo_predict()
    print(res)
