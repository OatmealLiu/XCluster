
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


def assign_init_label(args, knob_debug=False):
    def postprocess_answers(raw_answers):
        cleaned_answers = raw_answers.replace('Answer:', '').replace('answer:', '').strip().lower()
        cleaned_answers = cleaned_answers.replace("*", '').strip()
        return cleaned_answers

    if 'gpt' in args.model_llm:
        llm = GPTS(model="gpt-3.5-turbo", temperature=args.temperature_llm)
    else:
        llm = LLaMA3sAlpha(model=args.model_llm, temperature=0.6, max_new_tokens=256)

    s3_answers = load_json(os.path.join(args.answers_folder, args.answers_file_s3))

    s4_prompt_template = load_txt(os.path.join(args.questions_folder, args.questions_file_s4))

    for this_image_id, (this_image_key, this_image_entry) in tqdm(enumerate(s3_answers.items())):
        clrprint(10 * "==")
        clrprint(f"---> Assigining labels to Image {1+this_image_id}: {this_image_key}")
        clrprint(10 * "==")

        this_image_entry['s4_initial_labels'] = defaultdict()

        for rule, rule_description in this_image_entry['s3_rule_description'].items():
            post_rule_description = postprocess_caption(rule_description['text'])
            this_s4_prompt = (s4_prompt_template
                              .replace('[__RULE__]', rule)
                              .replace('[__RULE_CAPTIONING__]', post_rule_description))

            this_s4_answer = llm.infer(this_s4_prompt)
            this_s4_answer = postprocess_answers(this_s4_answer)

            clrprint(f"... labeled as {this_s4_answer}\n")

            this_image_entry['s4_initial_labels'][rule] = this_s4_answer

        if knob_debug and this_image_id >= 1:
            break

    total_used_token = llm.get_used_tokens()
    clrprint(f"---> s4 assigning initial lables procedure completed. Total used tokens = {total_used_token}")
    return s3_answers


def clean_init_labels(args, knob_debug=False):
    def postprocess_answers(raw_answers):
        pattern = r"\(.*?\)"
        answers = raw_answers.split("*")
        results = []
        for answ in answers:
            if len(answ) >= 3:
                modified_answ = re.sub(pattern, "", answ).lower().strip()
                results.append(modified_answ)
        return results

    llm = GPTS(model="gpt-4-turbo", temperature=args.temperature_llm)

    s4_answers = load_json(os.path.join(args.answers_folder, args.answers_file_s4))

    s5_prompt_template = load_txt(os.path.join(args.questions_folder, args.questions_file_s5))

    example_image_entry = next(iter(s4_answers.values()))
    s5_answers = {rule: {'init_num_clusters'   : 0, 'init_names_clusters'   : [],
                         'refined_num_clusters': 0, 'refined_names_clusters': []}
                  for rule in example_image_entry['s4_initial_labels'].keys()}

    for this_image_entry in s4_answers.values():
        for rule, init_label in this_image_entry['s4_initial_labels'].items():
            s5_answers[rule]['init_names_clusters'].append(init_label)

    for rule, this_rule_entry in s5_answers.items():
        init_cluster_counts    = Counter(this_rule_entry['init_names_clusters'])
        init_cluster_pair_dict = dict(init_cluster_counts)
        init_cluster_pair_text = '\n'.join(f"* {cname}: {count}"
                                           for cname, count in init_cluster_pair_dict.items())

        clrprint(10 * "==")
        clrprint(f"---> Refining cluster names for rule: {rule}")
        clrprint(10 * "==")

        this_s5_prompt = (s5_prompt_template
                          .replace('[__LEN__]',                str(len(init_cluster_pair_dict)))
                          .replace('[__RULE__]',               rule)
                          .replace('[__INIT_CLUSTER_PAIRS__]', init_cluster_pair_text))

        this_s5_answer = llm.infer(this_s5_prompt)
        this_s5_answer = deduplicate_list(postprocess_answers(this_s5_answer))

        this_rule_entry['refined_names_clusters'].extend(this_s5_answer)
        this_rule_entry['refined_num_clusters'] = len(this_s5_answer)

        this_rule_entry['init_names_clusters'] = deduplicate_list(this_rule_entry['init_names_clusters'])
        this_rule_entry['init_num_clusters']   = len(this_rule_entry['init_names_clusters'])

        clrprint(f"---> Refined labels from "
                 f"{this_rule_entry['init_num_clusters']} to {this_rule_entry['refined_num_clusters']}")
    total_used_token = llm.get_used_tokens()
    clrprint(f"---> s5 label refinement procedure completed. Total used tokens = {total_used_token}")
    return s5_answers



def extract_double_bullet(text):
    pattern = r"\*(.*?)\*"
    matches = re.findall(pattern, text)
    if len(matches) > 0:
        return matches[0].lower().strip()
    return None


def extract_single_bullet(text):
    split_answers = text.split('\n')
    for chunk in split_answers:
        if "*" in chunk:
            chunk = (chunk
                     .replace('*', '')
                     .replace(':', '')
                     .replace('"', '')
                     .strip().lower())
            return chunk
    return None


def extract_others(text):
    result = (text
              .replace('Answer', '')
              .replace('answer', '')
              .replace('ANSWER', '')
              .replace('*', '')
              .replace(':', '')
              .replace('"', '')
              .strip()
              .lower())
    return result


def try_assign_labels(this_prompt, candidate_lyst, llm, max_tries=10):
    def post_process_final_label(raw_answers):
        clrprint(raw_answers, c='green')
        if "ANSWER*" in raw_answers:
            c_blt = extract_others(raw_answers)
            return c_blt

        a_rlt = extract_double_bullet(raw_answers)
        if a_rlt is not None:
            return a_rlt

        b_rlt = extract_single_bullet(raw_answers)
        if b_rlt is not None:
            return b_rlt

        c_blt = extract_others(raw_answers)
        return c_blt

    retry_prompt = (
        'Your previous response "{}" is not from the predefined list of categories. '
        f'Please select the category from the predefined {len(candidate_lyst)}-categories list! Your response:'
    )

    num_tries = 0
    assigned_name = ''
    while assigned_name not in candidate_lyst:
        num_tries += 1
        print(f"........Retrying {num_tries} for assigning Labels .....")
        if (assigned_name == '') and (num_tries == 1):
            assigned_name = llm.infer(this_prompt)
            assigned_name = post_process_final_label(assigned_name)
        elif (assigned_name != '') and (num_tries <= max_tries):
            assigned_name = llm.infer(this_prompt)

            assigned_name = post_process_final_label(assigned_name)
        else:
            print(f"........RANDOMLY assigning Labels .....")
            assigned_name = random.choice(candidate_lyst)
        clrprint(f"---Assigned---> {assigned_name}")
    return assigned_name


def assign_final_label(args, knob_debug=False):
    if 'gpt' in args.model_llm:
        llm = GPTS(model="gpt-3.5-turbo", temperature=args.temperature_llm)
        max_tries = 3
    else:
        llm = LLaMA3sAlpha(model=args.model_llm, temperature=0.6, max_new_tokens=256)
        max_tries = 10

    s4_answers = load_json(os.path.join(args.answers_folder, args.answers_file_s4))
    s5_labels  = load_json(os.path.join(args.answers_folder, args.answers_file_s5))

    s6_prompt_template = load_txt(os.path.join(args.questions_folder, args.questions_file_s6))

    for this_image_id, (this_image_key, this_image_entry) in tqdm(enumerate(s4_answers.items())):
        clrprint(10 * "==")
        clrprint(f"---> Finnally Assigining labels to Image {1+this_image_id}: {this_image_key}")
        clrprint(10 * "==")

        this_image_entry['s6_initial_labels'] = defaultdict()
        this_image_entry['s6_refined_labels'] = defaultdict()

        for rule, rule_description in this_image_entry['s3_rule_description'].items():
            post_rule_description = postprocess_caption(rule_description['text'])

            if len(s5_labels[rule]['init_names_clusters']) > 800:
                sampled_names     = random.sample(s5_labels[rule]['init_names_clusters'], 800)
                init_names_prompt = "\n".join(['* {}'.format(n)
                                               for n in sampled_names])
            else:
                init_names_prompt = "\n".join(['* {}'.format(init_name)
                                               for init_name in s5_labels[rule]['init_names_clusters']])

            refined_names_prompt = "\n".join(['* {}'.format(refined_name)
                                              for refined_name in s5_labels[rule]['refined_names_clusters']])

            this_init_total_prompt    = (s6_prompt_template
                                         .replace('[__RULE__]',            rule)
                                         .replace('[__RULE_CAPTIONING__]', post_rule_description)
                                         .replace('[__LEN__]',             str(s5_labels[rule]['init_num_clusters']))
                                         .replace('[__CLUSTER_NAMES__]',   init_names_prompt))

            this_refined_total_prompt = (s6_prompt_template
                                         .replace('[__RULE__]',            rule)
                                         .replace('[__RULE_CAPTIONING__]', post_rule_description)
                                         .replace('[__LEN__]',             str(s5_labels[rule]['refined_num_clusters']))
                                         .replace('[__CLUSTER_NAMES__]',   refined_names_prompt))

            this_init_assignment      = try_assign_labels(this_prompt=this_init_total_prompt,
                                                          candidate_lyst=s5_labels[rule]['init_names_clusters'],
                                                          llm=llm,
                                                          max_tries=max_tries
                                                          )

            this_refined_assignment   = try_assign_labels(this_prompt=this_refined_total_prompt,
                                                          candidate_lyst=s5_labels[rule]['refined_names_clusters'],
                                                          llm=llm,
                                                          max_tries=max_tries
                                                          )

            this_image_entry['s6_initial_labels'][rule] = this_init_assignment
            this_image_entry['s6_refined_labels'][rule] = this_refined_assignment
        wandb.log({
            "image_id":  this_image_id
        })
        if knob_debug and this_image_id >= 1:
            break

    total_used_token = llm.get_used_tokens()
    clrprint(f"---> S6 final label assignments completed. Total used tokens = {total_used_token}")
    return s4_answers
