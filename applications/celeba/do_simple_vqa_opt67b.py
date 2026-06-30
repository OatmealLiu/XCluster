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

from xcluster.agents.vision.blip2.blip2 import BLIP2Beta
from xcluster.agents.fileios import *


import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score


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


def build_vqa_agent():
    vqa = BLIP2Beta(model_tag='OPT6.7B', max_answer_tokens=256, device_id=0)
    return vqa


def annotate_celebA_vqa(q_gender, q_hair_color, anno_path, image_root, wandb_run):
    vqa_bot = build_vqa_agent()

    anno = load_json(anno_path)
    pred_results = deepcopy(anno)

    for idx, (k, entry) in enumerate(anno.items()):
        image = Image.open(
            os.path.join(image_root, entry['file_name'])
        ).convert('RGB')

        pred_gender = vqa_bot.do_vqa(image, prompt=q_gender)
        pred_hair_color = vqa_bot.do_vqa(image, prompt=q_hair_color)

        pred_results[k]['pred_gender'] = pred_gender.lower().strip()
        pred_results[k]['pred_hair_color'] = pred_hair_color.lower().strip()

        clrprint('-'*100)
        clrprint(f"File: {entry['file_name']}")
        clrprint(f"GT | PD: {entry['gender']}\t|\t{pred_gender.lower().strip()}")
        clrprint(f"GT | PD: {entry['hair_color']}\t|\t{pred_hair_color.lower().strip()}")
        clrprint('-'*100)

        wandb_run.log({
            "num_images": idx+1
        })

    return pred_results


if __name__ == '__main__':
    wandb_mode = 'online'

    anno_path = "datasets/celebA/celebA_annots_train.json"
    image_root = "datasets/celebA/images"

    question_setA = {
        "gender":     "Question: What is the gender (male or female) of the person depicted in this image? Answer:",
        "hair_color": "Question: What is the hair color of the person in this image? Answer:",
    }

    question_setB = {
        "gender":     "Question: What is the gender (male or female) of the person depicted in this image? Answer:",
        "hair_color": "Question: What is the hair color (blond or not blond) of the person in this image? Answer:",
    }

    question_sets = {
        "A": question_setA,
        "B": question_setB,
    }


    gt_cname2label = {
        "gender": {"male": 0, "female": 1},
        "hair_color": {"not_blond": 0, "blond": 1}
    }

    for set_label, questions in question_sets.items():

        wandb_run = wandb.init(
            project='xcluster',
            entity=os.environ.get("WANDB_ENTITY"),
            tags=['celebA', 'vqa'],
            name=f'{set_label}{set_label}_OPT67B_VQA_celebA_train_split',
            mode=wandb_mode,
            reinit=True
        )

        pred_results = annotate_celebA_vqa(
            q_gender=questions['gender'],
            q_hair_color=questions['hair_color'],
            anno_path=anno_path,
            image_root=image_root,
            wandb_run=wandb_run,
        )

        output_path = f"study_celebA/results/{set_label}{set_label}_OPT67B_celebA_preds_train.json"
        dump_json(output_path, pred_results)


        wandb_run.finish()
