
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
        final_results, key_method, gt_annots, testing_rule, testing_level, user_selected_rule, sacc_calculator
):
    def map_pred_name2index(messy_pred_names):
        unique_names = set(messy_pred_names)
        mapper_name2index = {name: idx for idx, name in enumerate(unique_names)}
        mapped_pred_labels = np.array([mapper_name2index[name] for name in messy_pred_names])
        return mapped_pred_labels

    total_pred_names = []
    total_gt_names = []

    for image_id, image_entry in tqdm(final_results.items()):
        print(f"============== Image name: {image_id}")
        total_pred_names.append(str(image_entry[key_method][user_selected_rule]))
        total_gt_names.append(str(gt_annots[image_id][testing_rule][testing_level]))

    gt_class_names = deduplicate_list(deepcopy(total_gt_names))

    total_pred_labels = map_pred_name2index(total_pred_names)
    total_gt_labels = np.array([gt_class_names.index(str(n)) for n in total_gt_names])

    results = defaultdict()

    results['cACC'], results['NMI'], results['ARI'] = test_clustering(total_pred_labels, total_gt_labels)

    results['sACC'] = test_semantic_accuracy(pred_names=total_pred_names,
                                             gt_names=total_gt_names,
                                             encoder=sacc_calculator,
                                             template=None)
    return results


@torch.no_grad()
def test_grouping_results(args):
    clrprint("[Testing on {}]".format(args.dataset_name), c="green"),
    clrprint("> GT Rule = {}".format(args.testing_rule))
    clrprint("> Evaluator Name = {}".format(args.testing_model_name))
    clrprint("> Candidate File: {}".format(args.answers_file_s5))
    clrprint("> Pred File: {}".format(args.answers_file_s6))

    if args.testing_model_name == 'clip':
        sacc_calculator = CLIP(model_size=args.testing_model_size, device=args.device)
    elif args.testing_model_name == 'embedding3':
        sacc_calculator = Embedding3Model(model_size=args.testing_model_size, device=args.device)
    else:
        sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)

    s5_hrchy_labels = load_json(os.path.join(args.answers_folder, args.answers_file_s5))
    s6_results = load_json(os.path.join(args.answers_folder, args.answers_file_s6))


    gt_annots = load_json(args.hrchy_annotations)
    annotation_levels = ["l1", "l2", "l3"]
    all_results = []
    for testing_level in annotation_levels:
        for rule, s5_rule_entry in s5_hrchy_labels.items():
            init_eval_results = do_test(final_results=s6_results,
                                        key_method='s6_init_labels',
                                        gt_annots=gt_annots,
                                        testing_rule=args.testing_rule,
                                        testing_level=testing_level,
                                        user_selected_rule=rule,
                                        sacc_calculator=sacc_calculator)

            this_rule_l1_results = do_test(final_results=s6_results,
                                           key_method='s6_l1_labels',
                                           gt_annots=gt_annots,
                                           testing_rule=args.testing_rule,
                                           testing_level=testing_level,
                                           user_selected_rule=rule,
                                           sacc_calculator=sacc_calculator)

            this_rule_l2_results = do_test(final_results=s6_results,
                                           key_method='s6_l2_labels',
                                           gt_annots=gt_annots,
                                           testing_rule=args.testing_rule,
                                           testing_level=testing_level,
                                           user_selected_rule=rule,
                                           sacc_calculator=sacc_calculator)

            this_rule_l3_results = do_test(final_results=s6_results,
                                           key_method='s6_l3_labels',
                                           gt_annots=gt_annots,
                                           testing_rule=args.testing_rule,
                                           testing_level=testing_level,
                                           user_selected_rule=rule,
                                           sacc_calculator=sacc_calculator)
            this_evaluation_results = \
                f"""
                ---
                [Testing on {args.dataset_name}]
                ---
                > GT Rule             = {args.testing_rule}
                > GT Level            = {testing_level.upper()}

                > User-selected Rule  = {rule}
                > Evaluator Name      = {args.testing_model_name}

                [Init Label Results]:
                > Clustering ACC = {100 * init_eval_results['cACC']:.2f}
                > Semantic ACC   = {100 * init_eval_results['sACC']:.2f}
                > NMI            = {100 * init_eval_results['NMI']:.2f}
                > ARI            = {100 * init_eval_results['ARI']:.2f}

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
            all_results.append(this_evaluation_results)
    return all_results
