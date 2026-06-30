import json
from PIL import Image
import os
from xcluster.datasets.ds_utils import *

from typing import Callable
from typing import Any
from torch.utils.data import Dataset
import torch
import numpy as np

from tqdm import tqdm
from scipy.optimize import linear_sum_assignment as linear_assignment

import faiss


class Sun2C(Dataset):
    all_taxonomies = {
        'place': [],
        'architectural_style': [],
        'origin': [],
    }

    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "val",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = os.path.join(root, 'val2017')
        self.taxonomy = taxonomy
        self.split = split
        self.transform = transform

        annot_path = os.path.join(root, 'coco4c_val_annots.json')
        annots = load_json(annot_path)
        self.annotations = annots
        self.class_name_to_label = {
            name: idx for idx, name in enumerate(self.all_taxonomies[taxonomy])
        }

        self.filenames = sorted(
            [fname for fname, meta in annots.items() if meta["split"] == split]
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        fname = self.filenames[index]
        img_path = os.path.join(self.image_root, f"{fname}.jpg")
        image = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            image = self.transform(image)

        class_name = self.annotations[fname][self.taxonomy]
        target = self.class_name_to_label[class_name]

        return image, target

    def _get_all_taxonomy_targets(self, taxonomy):
        class_name_to_label = {
            name: idx for idx, name in enumerate(self.all_taxonomies[taxonomy])
        }

        all_targets = []
        for fname in self.filenames:
            class_name = self.annotations[fname][taxonomy]
            target = class_name_to_label[class_name]
            all_targets.append(target)

        return all_targets


if __name__ == '__main__':
    pass
