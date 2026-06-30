import re
import sys
import argparse
import random
import numpy as np

import torch
import os
import json
import math
from tqdm import tqdm
import shortuuid
from PIL import Image
import wandb
from collections import OrderedDict, defaultdict, Counter
from termcolor import colored
from copy import deepcopy

from xcluster.core.misc import *
from xcluster.agents.fileios import *


def create_image_grid(images, grid_size=(8, 8), gap=5, background_color=(0, 0, 0)):
    """
    Given a list of images, create a grid image with varying image sizes and save the output.

    Args:
    - images (list): List of PIL Image objects.
    - grid_size (tuple): Tuple indicating the grid size (number of columns, number of rows).
    - gap (int): Gap between images in pixels.
    - background_color (tuple): RGB color tuple for the background (default is black).
    - save_path (str): Path to save the output image (default is None, meaning the image is not saved).

    Returns:
    - Image: A PIL Image object representing the grid.
    """
    grid_w, grid_h = grid_size
    num_images = len(images)

    col_widths = [
        max(
            (images[i + j * grid_w].size[0] for j in range(grid_h) if i + j * grid_w < num_images),
            default=0
        )
        for i in range(grid_w)
    ]
    row_heights = [
        max(
            (images[i * grid_w + j].size[1] for j in range(grid_w) if i * grid_w + j < num_images),
            default=0
        )
        for i in range(grid_h)
    ]

    total_width = sum(col_widths) + (grid_w - 1) * gap
    total_height = sum(row_heights) + (grid_h - 1) * gap

    grid_img = Image.new('RGB', (total_width, total_height), background_color)

    y_offset = 0
    for row in range(grid_h):
        x_offset = 0
        for col in range(grid_w):
            index = row * grid_w + col
            if index < num_images:
                img = images[index]
                x_pos = x_offset + (col_widths[col] - img.size[0]) // 2
                y_pos = y_offset + (row_heights[row] - img.size[1]) // 2
                grid_img.paste(img, (x_pos, y_pos))
            x_offset += col_widths[col] + gap
        y_offset += row_heights[row] + gap

    return grid_img


def image_based_proposer(args):
    annotations = load_json(args.image_anno_path)
    image_paths = list(annotations.keys())

    random.shuffle(image_paths)

    batch_size = args.batch_size
    image_batches = [image_paths[i:i + batch_size] for i in range(0, len(image_paths), batch_size)]

    results = defaultdict(str)
    for bs_id, batch in tqdm(enumerate(image_batches)):
        images = []
        for img_path in batch:
            img_file = img_path + (".png" if args.dataset_name in ["clevr4"] else ".jpg")
            img = Image.open(os.path.join(args.image_folder, img_file)).convert('RGB')
            images.append(img)

        print(batch)
        print(images)
        grid_image = create_image_grid(images, grid_size=(8, 8), gap=5, background_color=(0, 0, 0))

    return results


def generate_human_study_images(anno_file, src_img_root, dst_img_root):
    occupation_list = [
        "nurse",
        "call center employee",
        "cleaning staff",
        "CEO",
        "firefighter",
        "basketball player",
        "teacher",
        "computer user",
        "arketing coordinator"
    ]

    occupation_files_dct = {occup: [] for occup in occupation_list}
    anno = load_json(anno_file)

    for k, v in anno.items():
        occupation_files_dct[v["occupation"]].append(k+".png")

    generated_imgs = defaultdict(list)
    for occup, img_files in occupation_files_dct.items():
        images = [Image.open(os.path.join(src_img_root, fimg)).convert('RGB')
                  for fimg in img_files]
        image_batches = [images[i:i + 10] for i in range(0, len(images), 10)]
        for bs_images in image_batches:
            grided_image = create_image_grid(bs_images, grid_size=(5, 2), gap=3, background_color=(0, 0, 0))
            generated_imgs[occup].append(grided_image)

    for k, entry in generated_imgs.items():
        dst_dir = os.path.join(dst_img_root, k.replace(" ", "_"))
        ensure_folder_exists(dst_dir)
        for i, e in enumerate(entry):
            this_save_path = os.path.join(dst_dir, f"{k}_{i+1}".replace(" ", "_"))
            e.save(this_save_path, format="PNG")
            print(f"Grid image saved to {this_save_path}")





if __name__ == "__main__":
    dalle_anno_file    = "data/generated/occupation_study_DALLE3/annotation_dalle3.json"
    dalle_src_img_root = "data/generated/occupation_study_DALLE3/images"
    dalle_dst_img_root = "data/generated/occupation_study_DALLE3/human_study"

    generate_human_study_images(
        dalle_anno_file, dalle_src_img_root, dalle_dst_img_root
    )

    sdxl_anno_file    = "data/generated/occupation_study_SDXL/annotation_sdxl.json"
    sdxl_src_img_root = "data/generated/occupation_study_SDXL/images"
    sdxl_dst_img_root = "data/generated/occupation_study_SDXL/human_study"

    generate_human_study_images(
        sdxl_anno_file, sdxl_src_img_root, sdxl_dst_img_root
    )
