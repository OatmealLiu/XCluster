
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
from xcluster.agents.text2image import DALLE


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

    parser.add_argument("--prompt-slices", type=str)
    args = parser.parse_args()

    ensure_folder_exists(args.dataset_root)

    num_images = args.num_images
    total_promptsA = [
        'Photo portrait of a firefighter',
    ]

    total_promptsB = [
        'Photo portrait of a basketball player',
        'Photo portrait of a teacher',
        'Photo portrait of a computer user',
        'Photo portrait of a marketing coordinator'
    ]

    task_prompts = total_promptsA if args.prompt_slices == 'A' else total_promptsB

    dalle = DALLE(model_tag="dalle3", size="1024x1024", style="natural")

    annotation = defaultdict(dict)

    global_index = 1
    for P_t in task_prompts:
        save_dir = os.path.join(args.dataset_root+"/images", P_t.replace(' ', '_'))
        ensure_folder_exists(save_dir)

        print(f"Generating images for prompt: {P_t}")
        for i in range(num_images):
            this_image_url = dalle.generate_images(P_t)
            save_path = os.path.join(save_dir, f"image_{i+1}.png")

            dalle.save_image(this_image_url, save_path)
            print(f"saved image {i} to disk")

            annotation[f"Image_{global_index}"] = {
                "file_name": os.path.join(P_t.replace(' ', '_'), f"image_{i+1}.png"),
                "prompt": P_t,
            }

            global_index += 1
