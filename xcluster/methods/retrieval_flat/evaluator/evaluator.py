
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


@torch.no_grad()
def do_test(
        final_results, key_method, gt_class_names, pred_cluster_names, testing_rule, user_selected_rule, sacc_calculator
):
    mapper_name2label = {
        'gt'  : {str(name): label for label, name in enumerate(gt_class_names)},
        'pred': {name: label for label, name in enumerate(pred_cluster_names)},
    }

    total_names = {'gt': [], 'pred': []}

    for image_id, image_entry in tqdm(final_results.items()):
        print(f"============== Image name: {image_id}")
        total_names['gt'].append(str(image_entry[testing_rule]))
        total_names['pred'].append(str(image_entry[key_method][user_selected_rule]))

    total_labels = {
        'gt'  : np.array([mapper_name2label['gt'][gt_name] for gt_name in total_names['gt']]),
        'pred': np.array([mapper_name2label['pred'][pred_name] for pred_name in total_names['pred']]),
    }

    clustering_acc, nmi, ari = test_clustering(total_labels['pred'], total_labels['gt'])

    semantic_acc = test_semantic_accuracy(pred_names=total_names['pred'],
                                          gt_names=total_names['gt'],
                                          encoder=sacc_calculator,
                                          template=None)
    results = {
        'cACC': clustering_acc,
        'sACC': semantic_acc,
        'NMI' : nmi,
        'ARI' : ari,
    }
    return results


@torch.no_grad()
def test_grouping_results(args):
    clrprint("[Testing on {}]".format(args.dataset_name), c="light_green"),
    clrprint("> GT Rule = {}".format(args.testing_rule))
    clrprint("> User-selected Rule = {}".format(args.user_selected_rule))
    clrprint("> Evaluator Name = {}".format(args.testing_model_name))
    clrprint("> Candidate File: {}".format(args.answers_file_s5))
    clrprint("> Pred File: {}".format(args.answers_file_s6))

    dataloader, gt_class_names, gt_num_clusters = build_dataset(args)

    if args.testing_model_name == 'clip':
        sacc_calculator = CLIP(model_size=args.testing_model_size, device=args.device)
    elif args.testing_model_name == 'embedding3':
        sacc_calculator = Embedding3Model(model_size=args.testing_model_size, device=args.device)
    else:
        sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)
    
    s5_labels = load_json(os.path.join(args.answers_folder, args.answers_file_s5))
    s6_results = load_json(os.path.join(args.answers_folder, args.answers_file_s6))
    selected_rule_labels = s5_labels[args.user_selected_rule]

    init_cluster_names    = selected_rule_labels['init_names_clusters']
    refined_cluster_names = selected_rule_labels['refined_names_clusters']

    init_eval_results    = do_test(final_results=s6_results,
                                   key_method='s6_initial_labels',
                                   gt_class_names=gt_class_names,
                                   pred_cluster_names=init_cluster_names,
                                   testing_rule=args.testing_rule,
                                   user_selected_rule=args.user_selected_rule,
                                   sacc_calculator=sacc_calculator)

    refined_eval_results = do_test(final_results=s6_results,
                                   key_method='s6_refined_labels',
                                   gt_class_names=gt_class_names,
                                   pred_cluster_names=refined_cluster_names,
                                   testing_rule=args.testing_rule,
                                   user_selected_rule=args.user_selected_rule,
                                   sacc_calculator=sacc_calculator)


    evaluation_results = \
        f"""
        ---
        [Testing on {args.dataset_name}]
        ---
        > GT Rule                  = {args.testing_rule}
        > User-selected Rule       = {args.user_selected_rule}
        > Evaluator Name           = {args.testing_model_name}
        > Candidate File           = {args.answers_file_s5}
        > Pred File                = {args.answers_file_s6}
    
        [Initial Assignments Results]: reasoned {len(init_cluster_names)}
        > Clustering ACC = {100 * init_eval_results['cACC']:.2f}
        > Semantic ACC   = {100 * init_eval_results['sACC']:.2f}
        > NMI            = {100 * init_eval_results['NMI']:.2f}
        > ARI            = {100 * init_eval_results['ARI']:.2f}
    
        [Refined Assignments Results]: reasoned {len(refined_cluster_names)}
        > Clustering ACC = {100 * refined_eval_results['cACC']:.2f}
        > Semantic ACC   = {100 * refined_eval_results['sACC']:.2f}
        > NMI            = {100 * refined_eval_results['NMI']:.2f}
        > ARI            = {100 * refined_eval_results['ARI']:.2f}
        """
    return evaluation_results
