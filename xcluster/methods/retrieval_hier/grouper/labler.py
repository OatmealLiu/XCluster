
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


def do_test(args, encoder, sacc_calculator, tags, template="a photo of a [__TAG__]"):
    def map_pred_indices(messy_preds):
        valid_indices = set(messy_preds)
        indice_mapper = {old: new for new, old in enumerate(valid_indices)}
        mapped_preds = np.array([indice_mapper[pd] for pd in messy_preds])
        return mapped_preds

    dataloader, gt_class_names, gt_num_clusters = build_dataset(args)

    tag_embeddings = encoder.encode_text([template.replace("[__TAG__]", str(t)) for t in tags])

    total_preds = np.array([])
    total_labels = np.array([])

    total_pred_names = []
    total_label_names = []

    total_file_names = []
    for batch_idx, (images, labels, fnames) in enumerate(tqdm(dataloader)):
        images = images.to(args.device)
        labels = labels.to(args.device)

        img_embeddings = encoder.encode_image(images)

        similarity = img_embeddings @ tag_embeddings.T

        prediction = similarity.argmax(dim=1)
        names_prediction = [str(tags[pred_idx]) for pred_idx in prediction]

        total_preds = np.append(total_preds, prediction.cpu().numpy())
        total_pred_names.extend(names_prediction)
        total_file_names.extend(fnames)
        total_labels = np.append(total_labels, labels.cpu().numpy())
        names_label = [str(gt_class_names[gt_idx]) for gt_idx in labels]
        total_label_names.extend(names_label)
        for pd_name, gt_name in zip(total_pred_names, total_label_names):
            print(f"---> pd={pd_name} | gt={gt_name}")

    mapped_total_preds = map_pred_indices(total_preds)

    results = defaultdict()
    results['cACC'], results['NMI'], results['ARI'] = test_clustering(mapped_total_preds, total_labels)

    results['sACC'] = test_semantic_accuracy(pred_names=total_pred_names,
                                             gt_names=total_label_names,
                                             encoder=sacc_calculator,
                                             template=None)

    pred_statistics = {k: v for k, v in zip(total_file_names, total_pred_names)}
    return results, pred_statistics


def group_retrieval_all_rules(args):
    encoder = CLIP(model_size='ViT-L/14', device=args.device)
    sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)

    all_results = {}

    rule_hrchy_tag_pool  = load_json(
        os.path.join(args.answers_folder,
                     args.answers_file_s2_optimize.replace("optimized.json", "hrchy_tagged.json"))
    )

    rule_keys = []
    l1_stats = {}
    l2_stats = {}
    l3_stats = {}

    for this_rule, this_hrchy_taggs in rule_hrchy_tag_pool['hrchy tagged pool'].items():
        rule_keys.append(this_rule)

        rule_template = f"a photo in which the {this_rule} is [__TAG__]"

        this_rule_l1_results, this_rule_l1_stats = do_test(args,
                                                           encoder=encoder,
                                                           sacc_calculator=sacc_calculator,
                                                           tags=this_hrchy_taggs['l2_tags'],
                                                           template=rule_template)

        this_rule_l2_results, this_rule_l2_stats = do_test(args,
                                                           encoder=encoder,
                                                           sacc_calculator=sacc_calculator,
                                                           tags=this_hrchy_taggs['l1_tags'],
                                                           template=rule_template)

        this_rule_l3_results, this_rule_l3_stats = do_test(args,
                                                           encoder=encoder,
                                                           sacc_calculator=sacc_calculator,
                                                           tags=this_hrchy_taggs['l3_tags'],
                                                           template=rule_template)
        l1_stats[this_rule] = this_rule_l1_stats
        l2_stats[this_rule] = this_rule_l2_stats
        l3_stats[this_rule] = this_rule_l3_stats

        evaluation_results = \
            f"""
            ---
            [Testing on {args.dataset_name}]
            ---
            > GT Rule             = {args.testing_rule}
            > User-selected Rule  = {this_rule}
            > Evaluator Name      = {args.testing_model_name}

            [Clustering Results]:
            [L1 Label Results]:
            > Clustering ACC = {100 * this_rule_l1_results['cACC']:.2f}
            > Semantic ACC   = {100 * this_rule_l1_results['sACC']:.2f}
            > NMI            = {100 * this_rule_l1_results['NMI']:.2f}
            > ARI            = {100 * this_rule_l1_results['ARI']:.2f}

            [L2 Label Results]:
            > Clustering ACC = {100 * this_rule_l2_results['cACC']:.2f}
            > Semantic ACC   = {100 * this_rule_l2_results['sACC']:.2f}
            > NMI            = {100 * this_rule_l2_results['NMI']:.2f}
            > ARI            = {100 * this_rule_l2_results['ARI']:.2f}

            [L3 Label Results]:
            > Clustering ACC = {100 * this_rule_l3_results['cACC']:.2f}
            > Semantic ACC   = {100 * this_rule_l3_results['sACC']:.2f}
            > NMI            = {100 * this_rule_l3_results['NMI']:.2f}
            > ARI            = {100 * this_rule_l3_results['ARI']:.2f}
            """

        all_results[this_rule] = evaluation_results

    fname_keys = [fname for fname in l1_stats[rule_keys[0]].keys()]

    all_stats = {}
    for fname in fname_keys:
        this_l1_labels = {rule: l1_stats[rule][fname]
                          for rule in rule_keys}

        this_l2_labels = {rule: l2_stats[rule][fname]
                          for rule in rule_keys}

        this_l3_labels = {rule: l3_stats[rule][fname]
                          for rule in rule_keys}
        all_stats[fname] = {
            "s6_l1_labels": this_l1_labels,
            "s6_l2_labels": this_l2_labels,
            "s6_l3_labels": this_l3_labels,
        }
    return all_results, all_stats
