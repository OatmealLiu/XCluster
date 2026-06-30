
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


def group_retrieval(args):
    def map_pred_indices(messy_preds):
        valid_indices = set(messy_preds)
        indice_mapper = {old: new for new, old in enumerate(valid_indices)}
        mapped_preds = np.array([indice_mapper[pd] for pd in messy_preds])
        return mapped_preds

    encoder = CLIP(model_size='ViT-L/14', device=args.device)
    sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)

    dataloader, gt_class_names, gt_num_clusters = build_dataset(args)

    rule_tag_pool  = load_json(os.path.join(args.answers_folder, args.answers_file_s2_optimize))
    selected_taggs = rule_tag_pool['tagged pool'][args.user_selected_rule]
    template = f"a photo in which the {args.user_selected_rule} is [__TAG__]"

    tag_embeddings = encoder.encode_text([template.replace("[__TAG__]", str(cname)) for cname in selected_taggs])

    total_preds  = np.array([])
    total_labels = np.array([])

    total_pred_names  = []
    total_label_names = []

    for batch_idx, (images, labels, fnames) in enumerate(tqdm(dataloader)):
        images = images.to(args.device)
        labels = labels.to(args.device)

        img_embeddings = encoder.encode_image(images)

        similarity = img_embeddings @ tag_embeddings.T

        prediction = similarity.argmax(dim=1)
        names_prediction = [str(selected_taggs[pred_idx]) for pred_idx in prediction]

        total_preds = np.append(total_preds, prediction.cpu().numpy())
        total_pred_names.extend(names_prediction)
        total_labels = np.append(total_labels, labels.cpu().numpy())
        names_label  = [str(gt_class_names[gt_idx]) for gt_idx in labels]
        total_label_names.extend(names_label)
        for pd_name, gt_name in zip(total_pred_names, total_label_names):
            print(f"---> pd={pd_name} | gt={gt_name}")

    num_valid_taggs = len(set(total_preds))
    mapped_total_preds = map_pred_indices(total_preds)

    results = defaultdict()
    results['cACC'], results['NMI'], results['ARI'] = test_clustering(mapped_total_preds, total_labels)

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
        > User-selected Rule  = {args.user_selected_rule}
        > Evaluator Name      = {args.testing_model_name}
        > Pred File           = {args.answers_file_s2_optimize}
        > Candidate Tags      = {len(selected_taggs)}
        > Valid Tags          = {num_valid_taggs}

        [Clustering Results]:
        > Clustering ACC = {100 * results['cACC']:.2f}
        > Semantic ACC   = {100 * results['sACC']:.2f}
        > NMI            = {100 * results['NMI']:.2f}
        > ARI            = {100 * results['ARI']:.2f}
        """
    return evaluation_results


def group_retrieval_all_rules(args):
    def map_pred_indices(messy_preds):
        valid_indices = set(messy_preds)
        indice_mapper = {old: new for new, old in enumerate(valid_indices)}
        mapped_preds = np.array([indice_mapper[pd] for pd in messy_preds])
        return mapped_preds

    encoder = CLIP(model_size='ViT-L/14', device=args.device)
    sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)
    dataloader, gt_class_names, gt_num_clusters = build_dataset(args)

    all_results = {}
    rule_tag_pool  = load_json(os.path.join(args.answers_folder, args.answers_file_s2_optimize))
    for this_rule, this_selected_taggs in rule_tag_pool['tagged pool'].items():
        template       = f"a photo in which the {this_rule} is [__TAG__]"
        tag_embeddings = encoder.encode_text([template.replace("[__TAG__]", str(cname))
                                              for cname in this_selected_taggs])

        total_preds  = np.array([])
        total_labels = np.array([])

        total_pred_names  = []
        total_label_names = []

        for batch_idx, (images, labels, fnames) in enumerate(tqdm(dataloader)):
            images = images.to(args.device)
            labels = labels.to(args.device)

            img_embeddings = encoder.encode_image(images)

            similarity = img_embeddings @ tag_embeddings.T

            prediction = similarity.argmax(dim=1)
            names_prediction = [str(this_selected_taggs[pred_idx]) for pred_idx in prediction]

            total_preds = np.append(total_preds, prediction.cpu().numpy())
            total_pred_names.extend(names_prediction)
            total_labels = np.append(total_labels, labels.cpu().numpy())
            names_label  = [str(gt_class_names[gt_idx]) for gt_idx in labels]
            total_label_names.extend(names_label)
            for pd_name, gt_name in zip(total_pred_names, total_label_names):
                print(f"---> pd={pd_name} | gt={gt_name}")

        num_valid_taggs = len(set(total_preds))
        mapped_total_preds = map_pred_indices(total_preds)

        results = defaultdict()
        results['cACC'], results['NMI'], results['ARI'] = test_clustering(mapped_total_preds, total_labels)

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
            > Candidate Tags      = {len(this_selected_taggs)}
            > Valid Tags          = {num_valid_taggs}
    
            [Clustering Results]:
            > Clustering ACC = {100 * results['cACC']:.2f}
            > Semantic ACC   = {100 * results['sACC']:.2f}
            > NMI            = {100 * results['NMI']:.2f}
            > ARI            = {100 * results['ARI']:.2f}
            """

        all_results[this_rule] = evaluation_results
    return all_results
