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


class Coco4C(Dataset):
    all_taxonomies = {
        'action':
            [
                'repairing a toilet',
                'playing volleyball',
                'playing guitar',
                'haircutting',
                'cutting a cigar',
                'kayaking',
                'applauding',
                'tying a tie',
                'playing basketball',
                'washing dishes',
                'gardening',
                'texting messages',
                'repairing a car',
                'peeing',
                'cleaning the floor',
                'writing on a book',
                'feeding a horse',
                'singing',
                'baking',
                'hiking',
                'smoking',
                'riding an elephant',
                'pouring liquid',
                'waving hands',
                'swimming',
                'meditating',
                'fixing a bike',
                'cutting vegetables',
                'walking a dog',
                'reading a book',
                'celebrating',
                'queuing',
                'cutting a cake',
                'brushing teeth',
                'playing soccer',
                'jumping',
                'snowboarding',
                'playing',
                'touching animals',
                'pushing a cart',
                'watching tv',
                'rowing a boat',
                'taking photos',
                'running',
                'flying a kite',
                'riding a horse',
                'playing video games',
                'holding up an umbrella',
                'throwing a frisbee',
                'lying down',
                'riding a bike',
                'drinking',
                'cooking',
                'phoning',
                'chatting',
                'skiing',
                'driving',
                'surfing',
                'skateboarding',
                'playing baseball',
                'playing tennis',
                'using a computer',
                'posing',
                'eating',
                'not visible',
            ],
        'location':
            [
                'amusement or theme park',
                'healthcare facility',
                'virtual or digital space',
                'educational institution',
                'industrial area',
                'historical landmark',
                'public event or gathering',
                'store or market',
                'underground or enclosed space',
                'transportation hub',
                'zoo',
                'water body',
                'office or workplace',
                'park or recreational area',
                'restaurant or dining area',
                'sports facility',
                'natural environment',
                'urban area or city street',
                'residential area',
                'not visible',
            ],
        'mood':
            [
                'anxious',
                'sombre',
                'contemplative',
                'suspenseful',
                'serene',
                'nostalgic',
                'inspired',
                'whimsical',
                'romantic',
                'mysterious',
                'melancholic',
                'chaotic',
                'humorous',
                'vibrant',
                'peaceful',
                'energetic',
                'focused',
                'joyful',
                'relaxed',
                'adventurous',
                'not visible',
             ],
        'time_of_day_or_lighting_conditions':
            [
                'evening',
                'afternoon',
                'night',
                'morning',
                'indoor lighting',
                'midday',
                'not visible',
            ],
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


class Coco4CComplete(Dataset):
    all_taxonomies = {
        'action':
            [
                'repairing a toilet',
                'playing volleyball',
                'playing guitar',
                'haircutting',
                'cutting a cigar',
                'kayaking',
                'applauding',
                'tying a tie',
                'playing basketball',
                'washing dishes',
                'gardening',
                'texting messages',
                'repairing a car',
                'peeing',
                'cleaning the floor',
                'writing on a book',
                'feeding a horse',
                'singing',
                'baking',
                'hiking',
                'smoking',
                'riding an elephant',
                'pouring liquid',
                'waving hands',
                'swimming',
                'meditating',
                'fixing a bike',
                'cutting vegetables',
                'walking a dog',
                'reading a book',
                'celebrating',
                'queuing',
                'cutting a cake',
                'brushing teeth',
                'playing soccer',
                'jumping',
                'snowboarding',
                'playing',
                'touching animals',
                'pushing a cart',
                'watching tv',
                'rowing a boat',
                'taking photos',
                'running',
                'flying a kite',
                'riding a horse',
                'playing video games',
                'holding up an umbrella',
                'throwing a frisbee',
                'lying down',
                'riding a bike',
                'drinking',
                'cooking',
                'phoning',
                'chatting',
                'skiing',
                'driving',
                'surfing',
                'skateboarding',
                'playing baseball',
                'playing tennis',
                'using a computer',
                'posing',
                'eating',
            ],
        'location':
            [
                'amusement or theme park',
                'healthcare facility',
                'virtual or digital space',
                'educational institution',
                'industrial area',
                'historical landmark',
                'public event or gathering',
                'store or market',
                'underground or enclosed space',
                'transportation hub',
                'zoo',
                'water body',
                'office or workplace',
                'park or recreational area',
                'restaurant or dining area',
                'sports facility',
                'natural environment',
                'urban area or city street',
                'residential area',
            ],
        'mood':
            [
                'anxious',
                'sombre',
                'contemplative',
                'suspenseful',
                'serene',
                'nostalgic',
                'inspired',
                'whimsical',
                'romantic',
                'mysterious',
                'melancholic',
                'chaotic',
                'humorous',
                'vibrant',
                'peaceful',
                'energetic',
                'focused',
                'joyful',
                'relaxed',
                'adventurous',
             ],
        'time_of_day_or_lighting_conditions':
            [
                'evening',
                'afternoon',
                'night',
                'morning',
                'indoor lighting',
                'midday',
            ],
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

        annot_path = os.path.join(root, 'coco4c_val_annots_complete.json')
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



class RawCoco4CComplete:
    all_taxonomies = {
        'action':
            [
                'repairing a toilet',
                'playing volleyball',
                'playing guitar',
                'haircutting',
                'cutting a cigar',
                'kayaking',
                'applauding',
                'tying a tie',
                'playing basketball',
                'washing dishes',
                'gardening',
                'texting messages',
                'repairing a car',
                'peeing',
                'cleaning the floor',
                'writing on a book',
                'feeding a horse',
                'singing',
                'baking',
                'hiking',
                'smoking',
                'riding an elephant',
                'pouring liquid',
                'waving hands',
                'swimming',
                'meditating',
                'fixing a bike',
                'cutting vegetables',
                'walking a dog',
                'reading a book',
                'celebrating',
                'queuing',
                'cutting a cake',
                'brushing teeth',
                'playing soccer',
                'jumping',
                'snowboarding',
                'playing',
                'touching animals',
                'pushing a cart',
                'watching tv',
                'rowing a boat',
                'taking photos',
                'running',
                'flying a kite',
                'riding a horse',
                'playing video games',
                'holding up an umbrella',
                'throwing a frisbee',
                'lying down',
                'riding a bike',
                'drinking',
                'cooking',
                'phoning',
                'chatting',
                'skiing',
                'driving',
                'surfing',
                'skateboarding',
                'playing baseball',
                'playing tennis',
                'using a computer',
                'posing',
                'eating',
            ],
        'location':
            [
                'amusement or theme park',
                'healthcare facility',
                'virtual or digital space',
                'educational institution',
                'industrial area',
                'historical landmark',
                'public event or gathering',
                'store or market',
                'underground or enclosed space',
                'transportation hub',
                'zoo',
                'water body',
                'office or workplace',
                'park or recreational area',
                'restaurant or dining area',
                'sports facility',
                'natural environment',
                'urban area or city street',
                'residential area',
            ],
        'mood':
            [
                'anxious',
                'sombre',
                'contemplative',
                'suspenseful',
                'serene',
                'nostalgic',
                'inspired',
                'whimsical',
                'romantic',
                'mysterious',
                'melancholic',
                'chaotic',
                'humorous',
                'vibrant',
                'peaceful',
                'energetic',
                'focused',
                'joyful',
                'relaxed',
                'adventurous',
             ],
        'time_of_day_or_lighting_conditions':
            [
                'evening',
                'afternoon',
                'night',
                'morning',
                'indoor lighting',
                'midday',
            ],
    }

    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "val",
            transform: Callable = None,
    ):
        self.root = root
        self.image_root = os.path.join(root, 'val2017')
        self.taxonomy = taxonomy
        self.split = split
        self.transform = transform

        annot_path = os.path.join(root, 'coco4c_val_annots_complete.json')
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
    pass
