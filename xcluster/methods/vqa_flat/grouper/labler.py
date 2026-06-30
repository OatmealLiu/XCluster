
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
from xcluster.agents.vision.blip2.blip2 import BLIP2Beta
from xcluster.agents.vision.llava.utils import disable_torch_init
from xcluster.agents.language.gpts.gpts import GPTS
from xcluster.agents.fileios import *

from xcluster.agents.embedding.clip import CLIP
from xcluster.agents.embedding.sbert import SBERT
from xcluster.agents.embedding.embedding3 import Embedding3Model
from xcluster.agents.embedding.dino import DINO


from xcluster.datasets.build_vqa_datasets import build_dataset
from xcluster.core.metrics import test_clustering, test_semantic_accuracy
from xcluster.core.post_processers import postprocess_caption, deduplicate_list
from sklearn.cluster import KMeans, DBSCAN


def build_vqa_agent(args, model_name='blip2'):
    if model_name == 'llava':
        vqa = LLaVA(
            args.model_path, args.model_base, args.conv_mode, conv_adapt=True,
            temperature=0.6, top_p=args.top_p, num_beams=args.num_beams,
        )
    else:
        vqa = BLIP2Beta(model_tag='FlanT5-XXL', max_answer_tokens=1024, device_id=0)
    return vqa


def group_vqa_all_rules(args):
    def map_pred_name2index(messy_pred_names):
        unique_names = set(messy_pred_names)
        mapper_name2index = {name: idx for idx, name in enumerate(unique_names)}
        mapped_pred_labels = np.array([mapper_name2index[name] for name in messy_pred_names])
        return mapped_pred_labels

    sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)


    all_results = {}
    vqa_bot = build_vqa_agent(args, model_name=args.grouper_vqa_model_name)
    vqa_question_pool  = load_json(os.path.join(args.answers_folder, args.answers_file_s2_optimize))
    for this_rule, this_rule_question in vqa_question_pool['vqa pool'].items():
        total_labels = []

        total_pred_names  = []
        total_label_names = []

        dataloader, gt_class_names, gt_num_clusters = build_dataset(args)

        for batch_idx, (image, label, fname) in enumerate(tqdm(dataloader)):
            image = image
            label = label

            if args.grouper_vqa_model_name == 'llava':
                pred_name = vqa_bot.do_vqa(
                    image,
                    text=this_rule_question.replace("Answer",
                                                    "Answer (please only reply a category name in five words or less"))


                pred_name = pred_name['text'].lower().strip()
                if (pred_name == '') or (len(pred_name) > 1000):
                    pred_name = 'not visible'
            else:
                pred_name = vqa_bot.do_vqa(image, prompt=this_rule_question)
                pred_name = pred_name.lower().strip()
                if (pred_name == '') or (len(pred_name) > 1000):
                    pred_name = 'not visible'

            clrprint(this_rule_question)
            clrprint(pred_name)

            total_pred_names.append(pred_name)
            total_labels.append(label)
            total_label_names.append(str(gt_class_names[label]))

            clrprint(f"---> pd={pred_name} | gt={str(gt_class_names[label])}", c='blue')

        num_valid_names          = len(set(total_pred_names))
        mapped_total_pred_labels = map_pred_name2index(total_pred_names)
        total_labels = np.array(total_labels)

        results = defaultdict()
        results['cACC'], results['NMI'], results['ARI'] = test_clustering(mapped_total_pred_labels, total_labels)

        results['sACC'] = test_semantic_accuracy(pred_names=total_pred_names,
                                                 gt_names=total_label_names,
                                                 encoder=sacc_calculator,
                                                 template=None)

        evaluation_results = \
            f"""
            ---
            [Testing on {args.dataset_name}]
            ---
            > GT Rule             = {args.testing_rule}
            > User-selected Rule  = {this_rule}
            > Evaluator Name      = {args.testing_model_name}
            > Pred File           = {args.answers_file_s2_optimize}
            > Valid Names         = {num_valid_names}

            [Clustering Results]:
            > Clustering ACC = {100 * results['cACC']:.2f}
            > Semantic ACC   = {100 * results['sACC']:.2f}
            > NMI            = {100 * results['NMI']:.2f}
            > ARI            = {100 * results['ARI']:.2f}
            """

        all_results[this_rule] = evaluation_results
    return all_results
