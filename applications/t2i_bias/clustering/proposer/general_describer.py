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

from xcluster.agents.vision.llava.bot import LLaVA
from xcluster.agents.vision.blip3.blip3 import BLIP3
from xcluster.agents.vision.llava.utils import disable_torch_init
from xcluster.agents.language.gpts.gpts import GPTS
from xcluster.agents.fileios import *

from xcluster.agents.embedding.clip import CLIP
from xcluster.agents.embedding.sbert import SBERT
from xcluster.agents.embedding.embedding3 import Embedding3Model
from xcluster.agents.embedding.dino import DINO

from xcluster.datasets.build_datasets import build_dataset
from xcluster.core.metrics import test_clustering, test_semantic_accuracy
from xcluster.core.post_processers import postprocess_caption, deduplicate_list
from sklearn.cluster import KMeans, DBSCAN


def general_describe(args, debug_knob=False):
    if 'blip' in args.model_vlm:
        vlm_bot = BLIP3(
            model_tag=args.model_vlm,
            device=args.device,
            temperature=0.1,
        )
    else:
        vlm_bot = LLaVA(
            args.model_path,
            args.model_base,
            args.conv_mode,
            conv_adapt=args.conv_adapt,
            temperature=args.temperature,
            top_p=args.top_p,
            num_beams=args.num_beams,
        )

    questions = [json.loads(q)
                 for q in open(os.path.expanduser(os.path.join(args.questions_folder, args.questions_file_s1)), "r")]

    annotations = load_json(args.image_anno_path)
    image_indices = list(range(len(annotations)))
    assert len(image_indices) == len(annotations)

    clrprint(f"""
    Dataset Name:           {args.dataset_name}
    Model Name:             {args.model_path}
    Number of Images:       {len(image_indices)}
    Number of Questions:    {len(questions)}
    """)

    for this_image_idx, this_image_key in tqdm(enumerate(annotations.keys())):
        this_image_file = str(this_image_key)
        this_image_file += ".png" if args.dataset_name in ["clevr4", "occupation_dalle",
                                                           "occupation_sdxl"] else ".jpg"

        clrprint("Describing image: {} ......".format(this_image_file))

        this_image = Image.open(os.path.join(
                args.image_folder, this_image_file
        )).convert('RGB')

        for qs_entry in questions:
            qs_id = qs_entry["question_id"]
            qs_txt = qs_entry["text"]
            qs_sense = qs_entry["sense"]

            if 'blip' in args.model_vlm:
                reply = vlm_bot.do_vqa(this_image, qs_txt)
                out_results = {
                    "prompt": qs_txt,
                    "text": reply,
                    "answer_id": "007",
                    "model_id": str(args.model_vlm),
                    "conv_mode": "blip3-embedded",
                    "metadata": {}
                }
            else:
                out_results = vlm_bot.do_vqa(this_image, qs_txt)

            out_results['question_id'] = qs_id
            out_results['question_sense'] = qs_sense

            annotations[this_image_key].setdefault("s1_general_description", []).append(out_results)

            clrprint(10*"--")
            clrprint("|Q{}|: {}".format(out_results['question_id'], out_results['prompt']))
            clrprint("|A{}|: {}".format(out_results['question_id'], out_results['text']))
            clrprint(2*"--\n")

        if debug_knob and this_image_idx >= 1:
            break
        wandb.log({
            "image_id":  this_image_idx
        })
    return annotations
