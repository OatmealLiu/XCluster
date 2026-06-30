
import re
import random
import numpy as np

import torch
import os
import math
from tqdm import tqdm
import shortuuid
from PIL import Image
from collections import defaultdict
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

from xcluster.core.metrics import test_clustering, test_semantic_accuracy
from sklearn.cluster import KMeans, DBSCAN


def rule_based_describe(args, knob_debug=False):
    disable_torch_init()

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

    rules_pool = load_json(os.path.join(args.answers_folder, args.answers_file_s2_optimize))

    s3_prompt_template = load_txt(os.path.join(args.questions_folder, args.questions_file_s3))

    full_s3_answers = load_json(os.path.join(args.answers_folder, args.answers_file_s1))

    if args.chop_dataset > 1:
        s3_answers = get_chunk_dict(full_s3_answers, n=args.chop_dataset, k=args.chop_index-1)
    else:
        s3_answers = full_s3_answers

    image_indices       = list(range(len(s3_answers)))
    num_init_rules      = len(rules_pool['initial pool'])
    num_optimized_rules = len(rules_pool['optimized pool'])
    num_picked_rules    = len(rules_pool['picked pool'])

    clrprint(f"""
    Dataset Name:               {args.dataset_name}
    Model Name:                 {args.model_path}
    Number of Images:           {len(image_indices)}
    Number of Initial Rules:    {num_init_rules}
    Number of Optimized Rules:  {num_optimized_rules}
    Number of Picked Rules:     {num_picked_rules}
    """)

    global_idx = 0
    for this_image_key, this_image_entry in tqdm(s3_answers.items()):
        this_image_entry['s3_rule_description'] = defaultdict()

        this_image_file = this_image_key
        this_image_file += ".png" if args.dataset_name in ["clevr4", "occupation_dalle", "occupation_sdxl"] else ".jpg"

        this_image = Image.open(os.path.join(
                args.image_folder, this_image_file
        )).convert('RGB')

        for this_rule, this_rule_prompt in rules_pool['picked pool'].items():

            if 'blip' in args.model_vlm:
                reply = vlm_bot.do_vqa(this_image, this_rule_prompt)
                this_rule_description = {
                    "prompt": this_rule_prompt,
                    "text": reply,
                    "answer_id": "007",
                    "model_id": str(args.model_vlm),
                    "conv_mode": "blip3-embedded",
                    "metadata": {}
                }
            else:
                this_rule_description = vlm_bot.do_vqa(this_image, this_rule_prompt)


            this_image_entry['s3_rule_description'][this_rule] = this_rule_description

            clrprint(10 * "--")
            clrprint("|Q|: {}".format(this_rule_description['prompt']))
            clrprint("|A|: {}".format(this_rule_description['text']))
            clrprint(10 * "--")
            clrprint()

        global_idx += 1
        wandb.log({
            "image_id":  global_idx
        })
    return s3_answers
