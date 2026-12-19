# Buildetect

ResNet-18 + bidirectional LSTM for predicting when a building first appears in a sequence of orthophotos.

## Results

3,303 held-out buildings, 47,596 photos. Threshold selected on validation data (0.40).

| Test metric | Result | Buildings |
| --- | ---: | ---: |
| Exact first photo | 70.87% | 3,303 |
| Within one photo | 87.68% | 3,303 |
| First photo RMSE | 13.38 years | 3,280 |
| Construction year RMSE | 25.88 years | 3,302 |
| Construction year RMSE (1955 onward) | 15.65 years | 2,411 |

The first available photo can postdate construction by decades. RMSE excludes missing dates.

## Setup

### Dependencies

Setup using [uv](https://docs.astral.sh/uv/) for easy and fast package management.

```console
$ uv sync --extra cpu
```
or, for CUDA 12.6:
```console
$ uv sync --extra cu126
```

Activate the virtual environment:

```console
$ source .venv/bin/activate  # windows: .venv\Scripts\activate
```

#### Alternatively: pip

Target python version is 3.11.

```console
$ python -m venv .venv
$ source .venv/bin/activate  # windows: .venv\Scripts\activate
$ pip install -e .[cpu]  # or [cu126]
```

### Dataset

The dataset is private. Use `./dataset` or set `BUILDETECT_DATASET_DIR`.

```text
dataset/
├── buildings.csv
└── images/
    └── 4/
        ├── site_a/
        │   ├── 2008-04-20.png
        │   └── 2013-05-02.png
        └── site_b/
            └── 2019-06-03.png
```

`buildings.csv` needs a unique ID and construction year per building. WKT geometry is optional for RGB models.

```csv
building_id,construction_year,geometry
site_a,2011,"POLYGON ((0 0, 8 0, 8 5, 0 5, 0 0))"
site_b,2018,"POLYGON ((0 0, 6 0, 6 9, 0 9, 0 0))"
```

The folder `4/` denotes a 4 m buffer (`--data.buffer_size`). For one ZIP per building, use `--data.load_imgs_via_zip=true`. Plots and Label Studio require unpacked images.

Optional `layout.json` keys are `buildings_csv`, `images_dir` and `columns` (standard name to source column).

## Training

```console
$ lightning-classifier fit --config configs/classifier.yaml
$ lightning-classifier fit --help
$ tensorboard --logdir lightning_logs
```

The [RGB config](configs/classifier.yaml) uses July 2 of the recorded construction year as the label cutoff. Checkpoints include the 80/10/10 building split and the threshold selected on validation data.

## Evaluation

```console
$ evaluate-classifier lightning_logs/version_0/checkpoints/best.ckpt --split test --name model-test
```

The [evaluation notebook](notebooks/classifier-eval.ipynb) uses predictions from `evaluation_results/model-test/`.

## Label Studio

### Server

After creating a `.env` file (see [`.env.example`](.env.example)), a [Label Studio](https://labelstud.io/) server can be started with:

```console
$ . ./launch-label-studio.sh
```

> [!NOTE]
> API key is only required for subsequent scripts and can be updated after launching Label Studio for the first time and generating a key via the UI.

### Importing

After setting the API key in the .env file, evaluation results can be imported into Label Studio with:

```console
$ label-studio-sync --model-name <model_name>
```

(The model name corresponds to the respective folder inside `./evaluation_results/`.)

### Exporting

To export annotations from Label Studio, use:

```console
$ label-studio-export --project-name <project_name>
```

Unless customized in `label-studio-sync`, the project name is `Image Classification` (or, see Label Studio UI).

`annotations.csv` contains one row per building. Check `annotation_provenance.csv` for copied predictions before using labels for training.

### Training with Annotations

To load custom annotations during training, two parameters can be set:
- `--data.validated_annotations_path`, path to the annotations file.
- `--data.use_only_validated_annotations={true,false}`, defaults to `false`. If `true`, only buildings with annotations will be used in the data loader.

## Inference

### Export Portable Model

To export the model for inference, use:

```console
$ lightning-classifier-export <path_to_checkpoint>
```

The model will be exported to `./lightning_logs/<version_name>/model.onnx`.

### Inference Script

[classify_images.py](inference/classify_images.py) loads `model.onnx` and accepts Feather rows with image bytes (`image`) and `image_date` or `filename`. For multiple buildings, include `building_id`. Masked models also need WKT `geometry` and `buffer_size` (default 4).

[Inference dependencies](inference/requirements.txt)
