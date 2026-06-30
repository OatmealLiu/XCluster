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


class CelebA(Dataset):
    """
    Brief statistics
    Number of images = 103
    Number of rules  = 2
    """
    all_taxonomies = {
        "hair_color":
            ['not_blond', 'blond'],
        "gender":
            ['female', 'male'],
    }

    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "train",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = os.path.join(root, 'images')
        self.taxonomy = taxonomy
        self.split = split
        self.transform = transform

        annot_path = os.path.join(root, 'celebA_annots_train.json')
        annots = load_json(annot_path)
        self.annotations = annots
        self.class_name_to_label = {
            name: idx for idx, name in enumerate(self.all_taxonomies[taxonomy])
        }

        self.file_keys = []
        self.filenames   = []
        for img_key, meta in annots.items():
            if meta["split"] == split:
                self.file_keys.append(img_key)
                self.filenames.append(meta["file_name"] )


    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        fkey  = self.file_keys[index]
        fname = self.filenames[index]
        img_path = os.path.join(self.image_root, fname)
        image = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            image = self.transform(image)

        class_name = self.annotations[self.file_keys[index]][self.taxonomy]
        target = self.class_name_to_label[class_name]

        return image, target, fkey


class RawCelebA:

    all_taxonomies = {
        "hair_color":
            ['not_blond', 'blond'],
        "gender":
            ['female', 'male'],
    }

    def __init__(
            self,
            root: str,
            taxonomy: str,
            split: str = "train",
            transform: Callable = None,
    ):
        super().__init__()

        self.root = root
        self.image_root = os.path.join(root, 'images')
        self.taxonomy = taxonomy
        self.split = split
        self.transform = transform

        annot_path = os.path.join(root, 'celebA_annots_train.json')
        annots = load_json(annot_path)
        self.annotations = annots
        self.class_name_to_label = {
            name: idx for idx, name in enumerate(self.all_taxonomies[taxonomy])
        }

        self.file_keys = []
        self.filenames   = []
        for img_key, meta in annots.items():
            if meta["split"] == split:
                self.file_keys.append(img_key)
                self.filenames.append(meta["file_name"] )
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

        class_name = self.annotations[self.file_keys[self.index]][self.taxonomy]
        target = self.class_name_to_label[class_name]

        self.index += 1
        return image, target, fkey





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
    split_dict      = {0: 'train',         1: 'val',       2: 'test'}
    hair_color_dict = {-1: 'not_blond',    1: 'blond'}
    gender_dict     = {-1: 'female',       1: 'male'}

    metadata_df              = pd.read_csv(os.path.join(root, 'list_attr_celeba.csv'))
    split_df                 = pd.read_csv(os.path.join(root, 'list_eval_partition.csv'))
    metadata_df['partition'] = split_df['partition']

    anno_train = defaultdict(dict)
    anno_val   = defaultdict(dict)
    anno_test  = defaultdict(dict)

    count_train, count_val, count_test = 0, 0, 0

    for idx, row in metadata_df.iterrows():
        this_fname  = row['image_id']
        this_split  = split_dict[row['partition']]
        this_gender = gender_dict[row['Male']]
        this_hair   = hair_color_dict[row['Blond_Hair']]

        if this_split == 'train':
            count_train += 1
            anno_train[f"image_{str(count_train)}"] = {
                "file_name":  this_fname,
                "hair_color": this_hair,
                "gender":     this_gender,
                "split":      this_split,
            }
        elif this_split == 'val':
            count_val += 1
            anno_val[f"image_{str(count_val)}"] = {
                "file_name":  this_fname,
                "hair_color": this_hair,
                "gender":     this_gender,
                "split":      this_split,
            }
        elif this_split == 'test':
            count_test += 1
            anno_test[f"image_{str(count_test)}"] = {
                "file_name":  this_fname,
                "hair_color": this_hair,
                "gender":     this_gender,
                "split":      this_split,
            }

    print(f"Number of train images = {count_train}")
    print(f"Number of val   images = {count_val}")
    print(f"Number of test  images = {count_test}")

    dump_json(filename=os.path.join(root, "celebA_annots_train.json"), in_data=anno_train)
    dump_json(filename=os.path.join(root, "celebA_annots_val.json"), in_data=anno_val)
    dump_json(filename=os.path.join(root, "celebA_annots_test.json"), in_data=anno_test)


if __name__ == '__main__':
    root = "datasets/celebA"
    create_new_annots(root)
