import logging
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime
import pandas as pd
import torch
from torch.nn.utils.rnn import unpad_sequence

if __package__:
    from . import preprocess
else:
    import preprocess


PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]


def model_fn(model_dir: str | None = None) -> onnxruntime.InferenceSession:
    path = Path(model_dir or ".") / "sample-model.onnx"
    return onnxruntime.InferenceSession(path, providers=PROVIDERS)


def predict_fn(data: pd.DataFrame, model: onnxruntime.InferenceSession) -> pd.DataFrame:
    inputs = {item.name: item.shape for item in model.get_inputs()}
    channels, height, width = inputs["images"][-3:]
    batch = preprocess.preprocess_batch(
        data, image_size=(height, width), input_channels=channels
    )
    outputs = model.run(
        output_names=["logits"],
        input_feed={name: batch[name].numpy() for name in inputs},
    )

    logits = torch.from_numpy(outputs[0]).squeeze(-1)
    probabilities = torch.sigmoid(logits)

    probabilities = unpad_sequence(
        probabilities,
        lengths=batch["lengths"],
        batch_first=True,
    )
    ordered = pd.concat(batch["data"]).drop(columns=["image"])
    ordered["probabilities"] = np.concatenate([probs.numpy() for probs in probabilities])
    return ordered.sort_index(kind="stable")


def input_fn(request_body: bytes, request_content_type: str) -> pd.DataFrame:
    logger = logging.getLogger(__name__)

    if request_content_type == "application/json+feather":
        df = pd.read_feather(BytesIO(request_body))
        if "image" not in df:
            raise ValueError("Missing required column: image")
        df = df.dropna(subset=["image"]).copy()
        if df.empty:
            raise ValueError("No images supplied")

        if "buffer_size" not in df.columns:
            df["buffer_size"] = 4
            logger.warning("No 'buffer_size' column found. Defaulting to 4.")

        if "filename" not in df.columns and "image_date" not in df.columns:
            raise ValueError("Supply filename or image_date")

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
