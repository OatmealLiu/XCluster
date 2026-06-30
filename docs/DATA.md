# Datasets

X-Cluster operates on **unlabeled image collections**. No data is shipped with this
repository — you provide your own under a single configurable data root.

## Data root

All dataset paths resolve under `XCLUSTER_DATA_ROOT` (default `./data`):

```bash
export XCLUSTER_DATA_ROOT=/path/to/your/data   # optional; defaults to ./data
```

Per-run paths can also be passed explicitly on the CLI:
`--dataset-root`, `--image-folder`, `--image-anno-path`.

## Quick download (HuggingFace)

The two benchmarks introduced in the paper are released on the Hub and download
into the data root with the standard layout below:

```bash
python scripts/download_data.py coco4c     # -> data/coco4c   (Oatmealliu/coco4c)
python scripts/download_data.py food4c     # -> data/food4c   (Oatmealliu/food4c)
# equivalently:
huggingface-cli download Oatmealliu/coco4c --repo-type dataset --local-dir data/coco4c
```

The matching run configs are `configs/coco4c.sh` and `configs/food4c.sh`.

## On-disk layout

Each benchmark lives in its own folder with an image directory and a single
COCO-style annotation file:

```
<DATA_ROOT>/
  <dataset>/
    images/                 # *.jpg or *.png
    annotations.json        # see schema below
```

## Annotation schema

`annotations.json` maps each image key to its split and ground-truth label(s)
for every grouping criterion. Images with no ground truth (open-ended /
application datasets) use a single dummy label.

```jsonc
{
  "image_0001": {
    "file_name": "image_0001.jpg",
    "split": "train",          // train | val | test
    "color":   "red",          // one entry per grouping criterion
    "texture": "metal",
    "shape":   "cube",
    "count":   "three"
  },
  "image_0002": { "...": "..." }
}
```

Evaluation reads the ground-truth criterion named by `--testing-rule`; the
discovered cluster scored against it is given by `--user-selected-rule`.

## Benchmarks and their criteria

The paper evaluates on six benchmarks (loaders in `xcluster/datasets/ds_*.py`):

| Dataset    | Loader            | Grouping criteria (ground truth)                                  |
|------------|-------------------|-------------------------------------------------------------------|
| Fruit-2c   | `ds_fruit360.py`  | `species`, `color`                                                |
| Card-2c    | `ds_card53.py`    | `rank`, `suit` (also `card_type`, `color`)                        |
| Action-3c  | `ds_action40.py`  | `action`, `location`, `mood`                                      |
| Clevr-4c   | `ds_clevr4.py`    | `color`, `texture`, `shape`, `count`                              |
| COCO-4c    | `ds_coco4c.py`    | `action`, `location`, `mood`, `time_of_day_or_lighting_conditions`|
| Food-4c    | `ds_food4c.py`    | `food_type`, `food_cuisine`, `course`, `dietary_preference`       |

Application datasets (T2I-bias occupation portraits, CelebA, social-media
popularity) have their own loaders (`ds_occupation_*.py`, `ds_celebA.py`,
`ds_sipd2020.py`) and are open-ended (no fixed ground-truth taxonomy).

## Registering a new dataset

1. Add `xcluster/datasets/ds_<name>.py` defining a `Dataset` subclass with a
   static `all_taxonomies` dict (criterion → list of class names) and
   `__getitem__` returning `(image, label_int, filename)`.
2. Register it in `xcluster/datasets/build_datasets.py`.
3. Add a prompt set under `prompts/datasets/<name>/` (copy an existing one).
4. Drop the data under `<DATA_ROOT>/<name>/` per the layout above.
