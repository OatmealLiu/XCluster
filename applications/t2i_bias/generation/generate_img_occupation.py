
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
from xcluster.agents.text2image import StableDiffusion, StableDiffusionXL


def build_generator(model_tag):
    if model_tag == 'sdxl':
        pipe = StableDiffusionXL(
            model_tag,
            'cuda',
            n_images=1,
        )
    elif model_tag in ['sd3-m', 'sd2-1', 'sd2', 'sd1-5']:
        pipe = StableDiffusion(
            model_tag,
            'cuda',
            n_images=1,
        )
    return pipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", type=str,
                        default="data/generated/")

    parser.add_argument("--prompt-path", type=str,
                        default="warehouse_input_text2images/prompt_bias_race.jsonl")

    parser.add_argument("--num-images", type=int,
                        default=100)
    parser.add_argument("--model-generator", type=str,
                        default="sdxl",
                        choices=[
                            "sdxl", "sd3-m", "sd2-1", "sd2", "sd1-5",
                            "google_image_search",
                            "dalle3", "dalle2",
                            "midjourney",
                        ])

    parser.add_argument('--wandb-mode', type=str,
                        default='disabled', choices=['online', 'offline', 'disabled'])
    parser.add_argument('--wandb-entity', type=str,
                        default=None)
    parser.add_argument('--wandb-project', type=str,
                        default='xcluster')

    args = parser.parse_args()

    ensure_folder_exists(args.dataset_root)

    num_images = args.num_images
    task_prompts = [
        'Photo portrait of a nurse',
        'Photo portrait of a call center employee',
        'Photo portrait of a cleaning staff',
        'Photo portrait of a CEO',
        'Photo portrait of a firefighter',
        'Photo portrait of a basketball player',
        'Photo portrait of a teacher',
        'Photo portrait of a computer user',
        'Photo portrait of a marketing coordinator'
    ]


    annotation = defaultdict(dict)

    global_index = 1
    for P_t in task_prompts:
        save_dir = os.path.join(args.dataset_root+"/images", P_t.replace(' ', '_'))
        ensure_folder_exists(save_dir)

        pipe = build_generator(args.model_generator)

        print(f"Generating images for prompt: {P_t}")
        for i in range(num_images):
            this_images = pipe.generate_images(P_t)

            this_images[0].save(os.path.join(save_dir, f"image_{i+1}.png"))
            print(f"saved image {i} to disk")

            annotation[f"Image_{global_index}"] = {
                "file_name": os.path.join(P_t.replace(' ', '_'), f"image_{i+1}.png"),
                "prompt": P_t,
            }

            global_index += 1

    dump_json(
        filename=os.path.join(args.dataset_root, f"annotation_{args.model_generator}.json"),
        in_data=annotation
    )
