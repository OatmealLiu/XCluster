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


class Fruit360(Dataset):
    """
    Brief statistics
    Number of images = 103
    Number of rules  = 2
    """
    all_taxonomies = {
        "color":
            ['red and yellow',
             'black',
             'yellow and green and organge',
             'yellow',
             'purple and green and red',
             'orange',
             'green',
             'red and yellow and green',
             'red',
             'red and green',
             'pink',
             'brown',
             'yellow and green',
             'brown and yellow and orange and red',
             'red and yellow and green and purple and orange'],
        "species":
            ['cherry',
             'cherry and strawberries',
             'raspberry',
             'strawberry',
             'pear',
             'kachi',
             'salak',
             'tomato',
             'apples and pears',
             'physalis',
             'apple and apricot and peach and peach(flat) and pomegranate pear and plum',
             'apple and grape',
             'apples and peaches',
             'cherries and strawberries',
             'mango',
             'pomegranate',
             'grape and pear and mandarine',
             'dates',
             'plums and pears',
             'mangos and bananas',
             'lychee',
             'chestnut',
             'banana',
             'raspberry and apple',
             'apple',
             'lime',
             'peach',
             'huckleberry',
             'kiwi',
             'cactus fruits',
             'cocos and kiwi and orange and dates and salak and plum and tamarilo and maracuja',
             'cocos',
             'tangelo',
             'apple and apricot and peach and peach(flat) and pomegranate and pear and plum'],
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

        annot_path = os.path.join(root, 'fruit_360_annots.json')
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


class RawFruit360:
    """
    Brief statistics
    Number of images = 103
    Number of rules  = 2
    """
    all_taxonomies = {
        "color":
            ['red and yellow',
             'black',
             'yellow and green and organge',
             'yellow',
             'purple and green and red',
             'orange',
             'green',
             'red and yellow and green',
             'red',
             'red and green',
             'pink',
             'brown',
             'yellow and green',
             'brown and yellow and orange and red',
             'red and yellow and green and purple and orange'],
        "species":
            ['cherry',
             'cherry and strawberries',
             'raspberry',
             'strawberry',
             'pear',
             'kachi',
             'salak',
             'tomato',
             'apples and pears',
             'physalis',
             'apple and apricot and peach and peach(flat) and pomegranate pear and plum',
             'apple and grape',
             'apples and peaches',
             'cherries and strawberries',
             'mango',
             'pomegranate',
             'grape and pear and mandarine',
             'dates',
             'plums and pears',
             'mangos and bananas',
             'lychee',
             'chestnut',
             'banana',
             'raspberry and apple',
             'apple',
             'lime',
             'peach',
             'huckleberry',
             'kiwi',
             'cactus fruits',
             'cocos and kiwi and orange and dates and salak and plum and tamarilo and maracuja',
             'cocos',
             'tangelo',
             'apple and apricot and peach and peach(flat) and pomegranate and pear and plum'],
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

        annot_path = os.path.join(root, 'fruit_360_annots.json')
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
    root = "datasets/fruits360"
    dataset = Fruit360(root=root, taxonomy='color')
    print(f"{len(dataset)} images")
