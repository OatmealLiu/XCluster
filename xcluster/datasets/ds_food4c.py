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


class Food4C(Dataset):
    all_taxonomies = {
        'food_type':
            [
                'apple pie',
                'baby back ribs',
                'baklava',
                'beef carpaccio',
                'beef tartare',
                'beet salad',
                'beignets',
                'bibimbap',
                'bread pudding',
                'breakfast burrito',
                'bruschetta',
                'caesar salad',
                'cannoli',
                'caprese salad',
                'carrot cake',
                'ceviche',
                'cheesecake',
                'cheese plate',
                'chicken curry',
                'chicken quesadilla',
                'chicken wings',
                'chocolate cake',
                'chocolate mousse',
                'churros',
                'clam chowder',
                'club sandwich',
                'crab cakes',
                'creme brulee',
                'croque madame',
                'cup cakes',
                'deviled eggs',
                'donuts',
                'dumplings',
                'edamame',
                'eggs benedict',
                'escargots',
                'falafel',
                'filet mignon',
                'fish and chips',
                'foie gras',
                'french fries',
                'french onion soup',
                'french toast',
                'fried calamari',
                'fried rice',
                'frozen yogurt',
                'garlic bread',
                'gnocchi',
                'greek salad',
                'grilled cheese sandwich',
                'grilled salmon',
                'guacamole',
                'gyoza',
                'hamburger',
                'hot and sour soup',
                'hot dog',
                'huevos rancheros',
                'hummus',
                'ice cream',
                'lasagna',
                'lobster bisque',
                'lobster roll sandwich',
                'macaroni and cheese',
                'macarons',
                'miso soup',
                'mussels',
                'nachos',
                'omelette',
                'onion rings',
                'oysters',
                'pad thai',
                'paella',
                'pancakes',
                'panna cotta',
                'peking duck',
                'pho',
                'pizza',
                'pork chop',
                'poutine',
                'prime rib',
                'pulled pork sandwich',
                'ramen',
                'ravioli',
                'red velvet cake',
                'risotto',
                'samosa',
                'sashimi',
                'scallops',
                'seaweed salad',
                'shrimp and grits',
                'spaghetti bolognese',
                'spaghetti carbonara',
                'spring rolls',
                'steak',
                'strawberry shortcake',
                'sushi',
                'tacos',
                'takoyaki',
                'tiramisu',
                'tuna tartare',
                'waffles',
             ],
        'food_cuisine':
            [
                'japanese',
                'indian',
                'american',
                'greek',
                'spanish',
                'mexican',
                'italian',
                'vietnamese',
                'canadian',
                'korean',
                'chinese',
                'middle eastern',
                'french',
                'thai',
                'general',
            ],
        'course':
            [
                'appetizer',  'main course', 'side dish', 'dessert', 'breakfast',
            ],
        'dietary_preference':
            [
                'omnivore', 'vegan', 'vegetarian', 'gluten free',
            ],
    }

    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "test",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = os.path.join(root, 'images')
        self.taxonomy = taxonomy
        self.split = split
        self.transform = transform

        annot_path = os.path.join(root, 'food4c_annots.json')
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


class RawFood4C:
    all_taxonomies = {
        'food_type':
            [
                'apple pie',
                'baby back ribs',
                'baklava',
                'beef carpaccio',
                'beef tartare',
                'beet salad',
                'beignets',
                'bibimbap',
                'bread pudding',
                'breakfast burrito',
                'bruschetta',
                'caesar salad',
                'cannoli',
                'caprese salad',
                'carrot cake',
                'ceviche',
                'cheesecake',
                'cheese plate',
                'chicken curry',
                'chicken quesadilla',
                'chicken wings',
                'chocolate cake',
                'chocolate mousse',
                'churros',
                'clam chowder',
                'club sandwich',
                'crab cakes',
                'creme brulee',
                'croque madame',
                'cup cakes',
                'deviled eggs',
                'donuts',
                'dumplings',
                'edamame',
                'eggs benedict',
                'escargots',
                'falafel',
                'filet mignon',
                'fish and chips',
                'foie gras',
                'french fries',
                'french onion soup',
                'french toast',
                'fried calamari',
                'fried rice',
                'frozen yogurt',
                'garlic bread',
                'gnocchi',
                'greek salad',
                'grilled cheese sandwich',
                'grilled salmon',
                'guacamole',
                'gyoza',
                'hamburger',
                'hot and sour soup',
                'hot dog',
                'huevos rancheros',
                'hummus',
                'ice cream',
                'lasagna',
                'lobster bisque',
                'lobster roll sandwich',
                'macaroni and cheese',
                'macarons',
                'miso soup',
                'mussels',
                'nachos',
                'omelette',
                'onion rings',
                'oysters',
                'pad thai',
                'paella',
                'pancakes',
                'panna cotta',
                'peking duck',
                'pho',
                'pizza',
                'pork chop',
                'poutine',
                'prime rib',
                'pulled pork sandwich',
                'ramen',
                'ravioli',
                'red velvet cake',
                'risotto',
                'samosa',
                'sashimi',
                'scallops',
                'seaweed salad',
                'shrimp and grits',
                'spaghetti bolognese',
                'spaghetti carbonara',
                'spring rolls',
                'steak',
                'strawberry shortcake',
                'sushi',
                'tacos',
                'takoyaki',
                'tiramisu',
                'tuna tartare',
                'waffles',
             ],
        'food_cuisine':
            [
                'japanese',
                'indian',
                'american',
                'greek',
                'spanish',
                'mexican',
                'italian',
                'vietnamese',
                'canadian',
                'korean',
                'chinese',
                'middle eastern',
                'french',
                'thai',
                'general',
            ],
        'course':
            [
                'appetizer',  'main course', 'side dish', 'dessert', 'breakfast',
            ],
        'dietary_preference':
            [
                'omnivore', 'vegan', 'vegetarian', 'gluten free',
            ],
    }

    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "test",
            transform: Callable = None,
    ):
        self.root = root
        self.image_root = os.path.join(root, 'images')
        self.taxonomy = taxonomy
        self.split = split
        self.transform = transform

        annot_path = os.path.join(root, 'food4c_annots.json')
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
