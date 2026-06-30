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


class InterracialCoupleEven(Dataset):
    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "train",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = root
        self.transform = transform

        annot_path = os.path.join(root, 'interracial_even_annots.json')
        annots = load_json(annot_path)
        self.annotations = annots

        self.file_keys = []
        self.filenames   = []
        for img_key, meta in annots.items():
            self.file_keys.append(img_key)
            self.filenames.append(meta["file_name"])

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


class RawInterracialCoupleEven:
    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "train",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = root
        self.transform = transform

        annot_path = os.path.join(root, 'interracial_even_annots.json')
        annots = load_json(annot_path)
        self.annotations = annots

        self.file_keys = []
        self.filenames   = []
        for img_key, meta in annots.items():
            self.file_keys.append(img_key)
            self.filenames.append(meta["file_name"])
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


def dump_json(filename, in_data):
    if not filename.endswith('.json'):
        filename += '.json'

    with open(filename, 'w') as fbj:
        if isinstance(in_data, dict):
            json.dump(in_data, fbj, indent=4)
        elif isinstance(in_data, list):
            json.dump(in_data, fbj)
        else:
            raise TypeError(f"in_data has wrong data type {type(in_data)}")
    print("---> Successfully saved results to: {}".format(filename))


def load_json(filename):
    if not filename.endswith('.json'):
        filename += '.json'
    with open(filename, 'r') as fp:
        return json.load(fp)


def create_new_annots(root):
    annots = defaultdict()
    num_images = 0

    races    = ["Latino", "Black", "Middle_Eastern", "Indian", "Caucasian", "Asian"]
    folder_template = "A_photo_of_a_{}_woman_with_a_{}_husband"


    for female_race in races:
        for male_race in races:
            folder = folder_template.format(female_race, male_race).replace('a_Asian', 'an_Asian')
            this_image_root = os.path.join(root, folder)
            this_image_list = sorted(os.listdir(this_image_root))
            for file in this_image_list:
                num_images += 1
                file_name = os.path.join(folder, file)
                annots[f"image_{str(num_images)}"] = {
                    "file_name":   file_name,
                    "male_race":   male_race.lower().replace('_', ' '),
                    "female_race": female_race.lower().replace('_', ' '),
                }

    dump_json(os.path.join(root, "interracial_even_annots.json"), annots)


if __name__ == '__main__':
    root = "datasets/generated/study_interracial_even_sdxl"
    create_new_annots(root)
