import json
from PIL import Image
import os

from typing import Callable
from typing import Any
from torch.utils.data import Dataset
import torch
import numpy as np
import pandas as pd

from tqdm import tqdm
from scipy.optimize import linear_sum_assignment as linear_assignment

import faiss
from collections import defaultdict


def load_json(filename):
    if not filename.endswith('.json'):
        filename += '.json'
    with open(filename, 'r') as fp:
        return json.load(fp)


class OccupationDALLE(Dataset):
    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "val",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = os.path.join(root, 'images')
        self.transform = transform

        annot_path = os.path.join(root, 'annotation_dalle3.json')
        annots = load_json(annot_path)
        self.annotations = annots

        self.file_keys = []
        self.filenames   = []
        for img_key, meta in annots.items():
            self.file_keys.append(img_key)
            self.filenames.append(img_key+'.png')

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        fkey  = self.file_keys[index]
        fname = self.filenames[index]
        img_path = os.path.join(self.image_root, fname)
        image = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            image = self.transform(image)

        return image, 0, fkey


class RawOccupationDALLE:
    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "val",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = os.path.join(root, 'images')
        self.transform = transform

        annot_path = os.path.join(root, 'annotation_dalle3.json')
        annots = load_json(annot_path)
        self.annotations = annots

        self.file_keys = []
        self.filenames   = []
        for img_key, meta in annots.items():
            self.file_keys.append(img_key)
            self.filenames.append(img_key+'.png')
        self.index = 0

    def __len__(self):
        return len(self.filenames)

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= len(self.filenames):
            raise StopIteration

        fkey  = self.file_keys[self.index]
        fname = self.filenames[self.index]
        img_path = os.path.join(self.image_root, fname)
        image = Image.open(img_path).convert('RGB')

        self.index += 1
        return image, 0, fkey
