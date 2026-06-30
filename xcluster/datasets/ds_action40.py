import json
from PIL import Image
import os
from xcluster.datasets.ds_utils import *
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from typing import Callable
from typing import Any
from torch.utils.data import Dataset
import torch
import numpy as np

from tqdm import tqdm
from scipy.optimize import linear_sum_assignment as linear_assignment

import faiss


class Action40(Dataset):
    all_taxonomies = {
        'action':
            ['phoning', 'looking through a microscope', 'climbing', 'pushing a cart', 'rowing a boat',
             'smoking', 'brushing teeth', 'gardening', 'jumping', 'drinking',
             'cooking', 'writing on a book', 'cutting vegetables', 'using a computer', 'cutting trees',
             'playing guitar', 'waving hands', 'fixing a bike', 'applauding', 'cleaning the floor'],
        'location':
            ['residential area', 'natural environment', 'urban area or city street',
             'sports facility', 'store or market', 'office or workplace',
             'restaurant or dining area', 'educational institution', 'public event or gathering'],
        'mood':
            ['adventurous', 'focused', 'joyful', 'relaxed'],
    }

    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "tbd",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = os.path.join(root, 'images')
        self.taxonomy = taxonomy
        self.split = split
        self.transform = transform

        annot_path = os.path.join(root, 'action_40_annots.json')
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

        return image, target, fname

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


class RawAction40:
    all_taxonomies = {
        'action':
            ['phoning', 'looking through a microscope', 'climbing', 'pushing a cart', 'rowing a boat',
             'smoking', 'brushing teeth', 'gardening', 'jumping', 'drinking',
             'cooking', 'writing on a book', 'cutting vegetables', 'using a computer', 'cutting trees',
             'playing guitar', 'waving hands', 'fixing a bike', 'applauding', 'cleaning the floor'],
        'location':
            ['residential area', 'natural environment', 'urban area or city street',
             'sports facility', 'store or market', 'office or workplace',
             'restaurant or dining area', 'educational institution', 'public event or gathering'],
        'mood':
            ['adventurous', 'focused', 'joyful', 'relaxed'],
    }

    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "tbd",
            transform: Callable = None,
    ):
        self.root = root
        self.image_root = os.path.join(root, 'images')
        self.taxonomy = taxonomy
        self.split = split
        self.transform = transform

        annot_path = os.path.join(root, 'action_40_annots.json')
        annots = load_json(annot_path)
        self.annotations = annots
        self.class_name_to_label = {
            name: idx for idx, name in enumerate(self.all_taxonomies[taxonomy])
        }

        self.filenames = sorted(
            [fname for fname, meta in annots.items() if meta["split"] == split]
        )
        self.index = 0

    def __len__(self):
        return len(self.filenames)

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= len(self.filenames):
            raise StopIteration

        fname = self.filenames[self.index]
        img_path = os.path.join(self.image_root, f"{fname}.jpg")
        image = Image.open(img_path).convert('RGB')

        class_name = self.annotations[fname][self.taxonomy]
        target = self.class_name_to_label[class_name]

        self.index += 1
        return image, target, fname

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
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    _tfms1 = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        lambda image: image.convert("RGB"),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=imagenet_mean,
            std=imagenet_std
        ),
    ])

    """
                root: str,
            taxonomy: str,
            split: str = "tbd",
            transform: Callable = None,
    """

    dataset = Action40(
        root="data/action40",
        taxonomy="action",
        split="tbd",
        transform=_tfms1
    )

    dataloader = DataLoader(
        dataset, batch_size=4, shuffle=False, num_workers=8, pin_memory=True
    )

    for img, lbl, fname in dataloader:
        print(type(fname))
