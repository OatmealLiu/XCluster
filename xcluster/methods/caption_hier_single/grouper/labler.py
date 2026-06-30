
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
from xcluster.core.metrics import test_clustering, test_semantic_accuracy
from xcluster.core.post_processers import postprocess_caption, deduplicate_list

from xcluster.agents.vision import LLaVA
from xcluster.agents.vision.llava.utils import disable_torch_init
from xcluster.agents.embedding import CLIP, SBERT, Embedding3Model, DINO
from xcluster.agents.language import GPTS, LLaMA3sAlpha
from xcluster.agents.fileios import *


from xcluster.datasets.build_datasets import build_dataset
from sklearn.cluster import KMeans, DBSCAN


def assign_hrchy_label(args, wandb_run, knob_debug=False):
    def clean_label_names(name):
        cleaned_name = (name
                        .replace('_', '')
                        .replace('*', '')
                        .replace('-', '')
                        .replace("'", '')
                        .replace('"', '')
                        .replace(',', '')
                        .replace('.', '')
                        .strip().lower())
        return cleaned_name


    def parse_labels(text):
        lyst = text.split("*")
        lyst = [n.lower() for n in lyst]
        labels = {'l1': '', 'l2': '', 'l3': ''}
        for entry in lyst:
            if 'label 1' in entry:
                labels['l1'] = entry.replace('label 1', '').replace(':', '').strip()
            elif 'label 2' in entry:
                labels['l2'] = entry.replace('label 2', '').replace(':', '').strip()
            elif 'label 3' in entry:
                labels['l3'] = entry.replace('label 3', '').replace(':', '').strip()
            elif 'label1' in entry:
                labels['l1'] = entry.replace('label1', '').replace(':', '').strip()
            elif 'label2' in entry:
                labels['l2'] = entry.replace('label2', '').replace(':', '').strip()
            elif 'label3' in entry:
                labels['l3'] = entry.replace('label3', '').replace(':', '').strip()

        for k in labels.keys():
            if labels[k] == '':
                labels[k] = 'not visible'
        return labels


    if 'gpt' in args.model_llm:
        llm = GPTS(model="gpt-3.5-turbo", temperature=args.temperature_llm)
    else:
        llm = LLaMA3sAlpha(model=args.model_llm, temperature=0.6, max_new_tokens=256)

    s3_answers = load_json(os.path.join(args.answers_folder, args.answers_file_s3))

    s4_prompt_template = load_txt(os.path.join(args.questions_folder, args.questions_file_s4))

    for this_image_id, (this_image_key, this_image_entry) in tqdm(enumerate(s3_answers.items())):
        clrprint(10 * "==")
        clrprint(f"---> Assigining hierarchical labels to Image {1+this_image_id}: {this_image_key}")
        clrprint(10 * "==")

        this_image_entry['s4_l1_labels'] = defaultdict()
        this_image_entry['s4_l2_labels'] = defaultdict()
        this_image_entry['s4_l3_labels'] = defaultdict()

        for rule, rule_description in this_image_entry['s3_rule_description'].items():
            post_rule_description = postprocess_caption(rule_description['text'])

            this_s4_system_prompt = (s4_prompt_template
                                     .replace('[__RULE__]', rule))

            this_s4_answer = llm.infer(
                post_rule_description,
                system_prompt=this_s4_system_prompt
            )

            this_s4_answer = parse_labels(this_s4_answer)

            clrprint(f"... labeled as:")
            clrprint(this_s4_answer)

            this_image_entry['s4_l1_labels'][rule] = this_s4_answer['l1']
            this_image_entry['s4_l2_labels'][rule] = this_s4_answer['l2']
            this_image_entry['s4_l3_labels'][rule] = this_s4_answer['l3']

        wandb_run.log({
            "image_id":  this_image_id
        })
        if knob_debug and this_image_id >= 1:
            break

    total_used_token = llm.get_used_tokens()
    clrprint(f"---> s4 assigning initial lables procedure completed. Total used tokens = {total_used_token}")
    return s3_answers
