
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
from xcluster.agents.vision.blip3.blip3 import BLIP3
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


def clean_label_names(name):
    cleaned_name = (name
                    .replace('_', '')
                    .replace('*', '')
                    .replace('-', '')
                    .replace("'", '')
                    .replace('"', '')
                    .replace(',', '')
                    .replace('.', '')
                    .replace('most abstract', '')
                    .replace('mid semantic granularity', '')
                    .replace('most specific', '')
                    .replace('label', '')
                    .replace(':', '')
                    .strip().lower())
    return cleaned_name


def parser_answers_blip2(text):
    labels_list = [item.strip().lower() for item in text.split(",")]

    cleaned_labels_list = [clean_label_names(lname) for lname in labels_list]

    labels = {f'l{i + 1}': label for i, label in enumerate(cleaned_labels_list)}

    for key in ['l1', 'l2', 'l3']:
        labels.setdefault(key, '')

    for k in labels.keys():
        if labels[k] == '':
            labels[k] = 'not visible'
    return labels


def parse_answers_llava(text):
    pattern_parentheses = r"\s*\([^)]*\)"

    lyst = text.split("*")
    lyst = [n.lower().strip() for n in lyst]
    lyst = [re.sub(pattern_parentheses, "", n).strip() for n in lyst]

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


def build_vqa_agent(args, model_name='blip2'):
    if model_name == 'llava':
        vqa = LLaVA(
            args.model_path, args.model_base, args.conv_mode, conv_adapt=True,
            temperature=0.6, top_p=args.top_p, num_beams=args.num_beams,
        )
    elif model_name == 'blip3':
        vqa = BLIP3(
            model_tag='blip3-interleave',
            device=args.device,
            temperature=0.1,
            max_answer_tokens=256,
        )
    else:
        vqa = BLIP2Beta(model_tag='FlanT5-XXL', max_answer_tokens=256, device_id=0)
    return vqa


def do_test(test_pred_names, ground_truth_labels, ground_truth_names, sacc_calculator):
    def map_pred_name2index(messy_pred_names):
        unique_names = set(messy_pred_names)
        mapper_name2index = {name: idx for idx, name in enumerate(unique_names)}
        mapped_pred_labels = np.array([mapper_name2index[name] for name in messy_pred_names])
        return mapped_pred_labels

    mapped_total_pred_labels = map_pred_name2index(test_pred_names)
    total_labels = np.array(ground_truth_labels)

    results = defaultdict()
    results['cACC'], results['NMI'], results['ARI'] = test_clustering(mapped_total_pred_labels, total_labels)

    results['sACC'] = test_semantic_accuracy(pred_names=test_pred_names,
                                             gt_names=ground_truth_names,
                                             encoder=sacc_calculator,
                                             template=None)
    return results


def group_hrchy_vqa_all_rules(args, wandb_run):
    global_steps = 0

    sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)


    all_results = {}
    vqa_bot = build_vqa_agent(args, model_name=args.grouper_vqa_model_name)
    vqa_question_pool  = load_json(os.path.join(args.answers_folder, args.answers_file_s2_optimize))

    rule_keys = []
    l1_stats = {}
    l2_stats = {}
    l3_stats = {}

    for this_rule, this_rule_question in vqa_question_pool['vqa pool'].items():
        rule_keys.append(this_rule)

        total_labels = []

        total_pred_names  = {'l1_labels': [], 'l2_labels': [], 'l3_labels': []}
        total_label_names = []

        total_file_names = []

        dataloader, gt_class_names, gt_num_clusters = build_dataset(args)

        for batch_idx, (image, label, fname) in enumerate(tqdm(dataloader)):
            image = image
            label = label

            dict_pred_name = {'l1_labels': '', 'l2_labels': '', 'l3_labels': ''}
            if args.grouper_vqa_model_name == 'llava':
                pred_name_l1 = vqa_bot.do_vqa(image,
                                              text=this_rule_question.replace("Answer:",
                                                                              "(given an abstract and general answer) Answer (please only reply a category name in five words or less):"))
                pred_name_l2 = vqa_bot.do_vqa(image,
                                              text=this_rule_question.replace("Answer:",
                                                                              "Answer (please only reply a category name in five words or less):"))

                pred_name_l3 = vqa_bot.do_vqa(image,
                                              text=this_rule_question.replace("Answer:",
                                                                              "(give a very specific and fine-grained answer) Answer (please only reply a category name in five words or less):"))

                dict_pred_name['l1_labels'] = pred_name_l1['text'].lower().strip()
                dict_pred_name['l2_labels'] = pred_name_l2['text'].lower().strip()
                dict_pred_name['l3_labels'] = pred_name_l3['text'].lower().strip()

            else:
                pred_name_l1 = vqa_bot.do_vqa(image,
                                              prompt=this_rule_question.replace("Answer:",
                                                                                "(given an abstract and general answer) Answer:"))
                pred_name_l2 = vqa_bot.do_vqa(image,
                                              prompt=this_rule_question)

                pred_name_l3 = vqa_bot.do_vqa(image,
                                              prompt=this_rule_question.replace("Answer:",
                                                                                "(give a very specific and fine-grained answer) Answer:"))

                dict_pred_name['l1_labels'] = pred_name_l1.lower().strip()
                dict_pred_name['l2_labels'] = pred_name_l2.lower().strip()
                dict_pred_name['l3_labels'] = pred_name_l3.lower().strip()

            for k in dict_pred_name.keys():
                if (dict_pred_name[k] == '') or (len(dict_pred_name[k]) > 1000):
                    dict_pred_name[k] = 'not visible'

            clrprint(this_rule_question)

            clrprint(f"---> gt={str(gt_class_names[label])}", c='blue')
            clrprint(f"---> pds=:", c='blue')
            clrprint(dict_pred_name, c='blue')

            total_pred_names['l1_labels'].append(dict_pred_name['l1_labels'])
            total_pred_names['l2_labels'].append(dict_pred_name['l2_labels'])
            total_pred_names['l3_labels'].append(dict_pred_name['l3_labels'])
            total_file_names.append(fname)
            total_labels.append(label)
            total_label_names.append(str(gt_class_names[label]))


            global_steps += 1
            wandb_run.log({
                "steps": global_steps
            })

        this_rule_l1_results = do_test(test_pred_names=total_pred_names['l1_labels'],
                                       ground_truth_labels=total_labels,
                                       ground_truth_names=total_label_names,
                                       sacc_calculator=sacc_calculator)

        this_rule_l2_results = do_test(test_pred_names=total_pred_names['l2_labels'],
                                       ground_truth_labels=total_labels,
                                       ground_truth_names=total_label_names,
                                       sacc_calculator=sacc_calculator)

        this_rule_l3_results = do_test(test_pred_names=total_pred_names['l3_labels'],
                                       ground_truth_labels=total_labels,
                                       ground_truth_names=total_label_names,
                                       sacc_calculator=sacc_calculator)

        l1_stats[this_rule] = {fname: pred for fname, pred in zip(total_file_names, total_pred_names['l1_labels'])}
        l2_stats[this_rule] = {fname: pred for fname, pred in zip(total_file_names, total_pred_names['l2_labels'])}
        l3_stats[this_rule] = {fname: pred for fname, pred in zip(total_file_names, total_pred_names['l3_labels'])}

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
