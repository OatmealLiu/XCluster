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


class Card53(Dataset):
    """
    Brief statistics
    Number of images = 530
    Number of rules  = 4
    """
    all_taxonomies = {
        'card_type':
            ['ace of diamonds', 'ace of clubs', 'ace of hearts', 'ace of spades',
             'two of diamonds', 'two of clubs', 'two of hearts', 'two of spades',
             'three of diamonds', 'three of clubs', 'three of hearts', 'three of spades',
             'four of diamonds', 'four of clubs', 'four of hearts', 'four of spades',
             'five of diamonds', 'five of clubs', 'five of hearts', 'five of spades',
             'six of diamonds', 'six of clubs', 'six of hearts', 'six of spades',
             'seven of diamonds', 'seven of clubs', 'seven of hearts', 'seven of spades',
             'eight of diamonds', 'eight of clubs', 'eight of hearts', 'eight of spades',
             'nine of diamonds', 'nine of clubs', 'nine of hearts', 'nine of spades',
             'ten of diamonds', 'ten of clubs', 'ten of hearts', 'ten of spades',
             'jack of diamonds', 'jack of clubs', 'jack of hearts', 'jack of spades',
             'queen of diamonds', 'queen of clubs', 'queen of hearts', 'queen of spades',
             'king of diamonds', 'king of clubs', 'king of hearts', 'king of spades',
             'joker'],
        'suit':
            ['diamonds', 'clubs', 'hearts', 'spades', 'joker'],
        'rank':
            ['ace', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'jack', 'king', 'queen',
             'no rank'],
        'color':
            ['red', 'black', 'white', 'gold', 'green', 'blue', 'purple', 'joker'],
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

        annot_path = os.path.join(root, 'card_53_annots.json')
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


class RawCard53:
    """
    Brief statistics
    Number of images = 530
    Number of rules  = 4
    """
    all_taxonomies = {
        'card_type':
            ['ace of diamonds', 'ace of clubs', 'ace of hearts', 'ace of spades',
             'two of diamonds', 'two of clubs', 'two of hearts', 'two of spades',
             'three of diamonds', 'three of clubs', 'three of hearts', 'three of spades',
             'four of diamonds', 'four of clubs', 'four of hearts', 'four of spades',
             'five of diamonds', 'five of clubs', 'five of hearts', 'five of spades',
             'six of diamonds', 'six of clubs', 'six of hearts', 'six of spades',
             'seven of diamonds', 'seven of clubs', 'seven of hearts', 'seven of spades',
             'eight of diamonds', 'eight of clubs', 'eight of hearts', 'eight of spades',
             'nine of diamonds', 'nine of clubs', 'nine of hearts', 'nine of spades',
             'ten of diamonds', 'ten of clubs', 'ten of hearts', 'ten of spades',
             'jack of diamonds', 'jack of clubs', 'jack of hearts', 'jack of spades',
             'queen of diamonds', 'queen of clubs', 'queen of hearts', 'queen of spades',
             'king of diamonds', 'king of clubs', 'king of hearts', 'king of spades',
             'joker'],
        'suit':
            ['diamonds', 'clubs', 'hearts', 'spades', 'joker'],
        'rank':
            ['ace', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'jack', 'king', 'queen',
             'no rank'],
        'color':
            ['red', 'black', 'white', 'gold', 'green', 'blue', 'purple', 'joker'],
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

        annot_path = os.path.join(root, 'card_53_annots.json')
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
    root = "datasets/cards"
    dataset = Card53(root=root, taxonomy='color')
    print(f"{len(dataset)} images")
