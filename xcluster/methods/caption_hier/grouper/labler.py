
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
        llm = GPTS(model=args.model_llm, temperature=args.temperature_llm)
    else:
        llm = LLaMA3sAlpha(model=args.model_llm, temperature=0.6, max_new_tokens=256)

    s3_answers = load_json(os.path.join(args.answers_folder, args.answers_file_s3))

    s4_prompt_template = load_txt(os.path.join(args.questions_folder, args.questions_file_s4))

    global_idx = 0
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

        global_idx += 1
        wandb.log({
            "image_id":  global_idx
        })
        if knob_debug and this_image_id >= 1:
            break

    total_used_token = llm.get_used_tokens()
    clrprint(f"---> s4 assigning initial lables procedure completed. Total used tokens = {total_used_token}")
    return s3_answers


def generate_hierarchy_labels(args, knob_debug=False):
    def repair_and_parse_json(json_str):
        json_str = re.sub(r'(?<=["\]}])(\s*)(?=[{\["])', r'\1, ', json_str)

        json_str = re.sub(r'(?<=\{|,)(\s*)(\w+)(\s*:\s*)', r'\1"\2"\3', json_str)

        open_braces = json_str.count('{')
        close_braces = json_str.count('}')
        if open_braces > close_braces:
            json_str += '}' * (open_braces - close_braces)
        elif close_braces > open_braces:
            json_str = '{' * (close_braces - open_braces) + json_str

        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            print("Failed to parse JSON:", e)
            return None

    def check_answer(processed_answer):
        if processed_answer is None:
            return False

        if 'level 1' not in processed_answer:
            return False
        if 'level 2' not in processed_answer:
            return False
        if 'level 3' not in processed_answer:
            return False

        if len(processed_answer['level 1']) <= 1:
            return False
        if len(processed_answer['level 2']) <= 1:
            return False
        if len(processed_answer['level 3']) <= 1:
            return False

        return True


    if 'gpt' in args.model_llm:
        llm = GPTS(
            model="gpt-4-turbo",
            temperature=0.6
        )
    else:
        llm = GPTS(
            model="gpt-4-turbo",
            temperature=0.6
        )

    s4_answers = load_json(os.path.join(args.answers_folder, args.answers_file_s4))

    s5_prompt_template = load_txt(os.path.join(args.questions_folder, args.questions_file_s5))

    example_image_entry = next(iter(s4_answers.values()))
    s5_answers = {rule: {'init_number' : 0, 'init_names': [],
                         'l1_number'   : 0, 'l1_names'  : [],
                         'l2_number'   : 0, 'l2_names'  : [],
                         'l3_number'   : 0, 'l3_names'  : []}
                  for rule in example_image_entry['s4_initial_labels'].keys()}

    for this_image_entry in s4_answers.values():
        for rule, init_label in this_image_entry['s4_initial_labels'].items():
            s5_answers[rule]['init_names'].append(init_label)


    for rule, this_rule_entry in s5_answers.items():
        this_rule_entry['init_names']  = deduplicate_list(this_rule_entry['init_names'])
        this_rule_entry['init_number'] = len(this_rule_entry['init_names'])

        system_prompt = s5_prompt_template.replace('[__RULE__]', rule)
        user_prompt   = "\n".join(f"* {cname}" for cname in this_rule_entry['init_names'])

        clrprint(10 * "==")
        clrprint(f"---> Generate hierarchical names for rule: {rule}")
        clrprint(10 * "==")
        clrprint("System prompt:")
        clrprint(system_prompt)
        clrprint("User prompt:")
        clrprint(user_prompt)

        num_tries = 0
        flag_checked = False
        while not flag_checked and num_tries < 50:
            print(f"-----> Num tries: {num_tries}")
            this_s5_answer = llm.infer(user_prompt, system_prompt=system_prompt)
            print(this_s5_answer)
            this_s5_answer = repair_and_parse_json(this_s5_answer)
            flag_checked = check_answer(this_s5_answer)
            num_tries += 1

        for level in this_s5_answer.keys():
            new_list = [n.lower() for n in this_s5_answer[level]]
            this_s5_answer[level] = deduplicate_list(new_list)

        for level, names in this_s5_answer.items():
            clrprint(f"---> {level}: {names}", c='blue')

        this_rule_entry['l1_names'].extend(this_s5_answer['level 1'])
        this_rule_entry['l2_names'].extend(this_s5_answer['level 2'])
        this_rule_entry['l3_names'].extend(this_s5_answer['level 3'])


        this_rule_entry['l1_number'] = len(this_s5_answer['level 1'])
        this_rule_entry['l2_number'] = len(this_s5_answer['level 2'])
        this_rule_entry['l3_number'] = len(this_s5_answer['level 3'])


        clrprint(
            f"---> Generated Hierarchical labels from {this_rule_entry['init_number']} initial names to:"
            f"---> \t L1: {this_rule_entry['l1_number']} names"
            f"---> \t L2: {this_rule_entry['l2_number']} names"
            f"---> \t L3: {this_rule_entry['l3_number']} names"
        )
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


def try_assign_labels(system_prompt, caption_prompt, candidate_lyst, llm, max_tries=10):
    def post_process_final_label(raw_answers):
        clrprint(raw_answers, c='green')

        a_rlt = extract_double_bullet(raw_answers)
        if a_rlt is not None:
            return a_rlt

        b_rlt = extract_single_bullet(raw_answers)
        if b_rlt is not None:
            return b_rlt

        c_blt = extract_others(raw_answers)
        return c_blt


    num_tries = 0
    assigned_name = ''
    while assigned_name not in candidate_lyst:
        num_tries += 1
        print(f"........Retrying {num_tries} for assigning Labels .....")

        if (assigned_name == '') and (num_tries == 1):
            assigned_name = llm.infer(caption_prompt, system_prompt=system_prompt)
            assigned_name = post_process_final_label(assigned_name)
        elif (assigned_name != '') and (num_tries <= max_tries):
            assigned_name = llm.infer(caption_prompt, system_prompt=system_prompt)


            assigned_name = post_process_final_label(assigned_name)
        else:
            print(f"........RANDOMLY assigning Labels .....")
            assigned_name = random.choice(candidate_lyst)

    clrprint(f"---> Successfully assigned: {assigned_name}", c='blue')
    return assigned_name


def assign_final_label(args, knob_debug=False):
    if 'gpt' in args.model_llm:
        llm = GPTS(model=args.model_llm, temperature=args.temperature_llm)
        max_tries = 16
    else:
        llm = LLaMA3sAlpha(model=args.model_llm, temperature=0.6, max_new_tokens=256)
        max_tries = 16

    s4_answers = load_json(os.path.join(args.answers_folder, args.answers_file_s4))
    s5_hrchy_labels  = load_json(os.path.join(args.answers_folder, args.answers_file_s5))

    s6_prompt_template = load_txt(os.path.join(args.questions_folder, args.questions_file_s6))


    for this_image_id, (this_image_key, this_image_entry) in tqdm(enumerate(s4_answers.items())):
        clrprint(10 * "==")
        clrprint(f"---> Finnally Assigining labels to Image {1+this_image_id}: {this_image_key}")
        clrprint(10 * "==")

        this_image_entry['s6_init_labels']  = defaultdict()
        this_image_entry['s6_l1_labels']    = defaultdict()
        this_image_entry['s6_l2_labels']    = defaultdict()
        this_image_entry['s6_l3_labels']    = defaultdict()

        for rule, rule_description in this_image_entry['s3_rule_description'].items():
            post_rule_description = postprocess_caption(rule_description['text'])

            this_name_prompts = {

                "l1_names_prompt": "\n".join(['* {}'.format(n)
                                              for n in s5_hrchy_labels[rule]['l1_names']]),

                "l2_names_prompt": "\n".join(['* {}'.format(n)
                                              for n in s5_hrchy_labels[rule]['l2_names']]),

                "l3_names_prompt": "\n".join(['* {}'.format(n)
                                              for n in s5_hrchy_labels[rule]['l3_names']]),
            }

            if len(s5_hrchy_labels[rule]['init_names']) > 1024:
                sampled_names = random.sample(s5_hrchy_labels[rule]['init_names'], 1024)
                this_name_prompts["init_names_prompt"] = "\n".join(['* {}'.format(n)
                                                                   for n in sampled_names])
            else:
                this_name_prompts["init_names_prompt"] = "\n".join(['* {}'.format(n)
                                                                    for n in s5_hrchy_labels[rule]['init_names']])

            this_system_prompts = {
                "init_system_prompt": (s6_prompt_template
                                       .replace('[__RULE__]', rule)
                                       .replace('[__CLUSTER_NAMES__]', this_name_prompts['init_names_prompt'])),

                "l1_system_prompt":   (s6_prompt_template
                                       .replace('[__RULE__]', rule)
                                       .replace('[__CLUSTER_NAMES__]', this_name_prompts['l1_names_prompt'])),

                "l2_system_prompt":   (s6_prompt_template
                                       .replace('[__RULE__]', rule)
                                       .replace('[__CLUSTER_NAMES__]', this_name_prompts['l2_names_prompt'])),

                "l3_system_prompt":   (s6_prompt_template
                                       .replace('[__RULE__]', rule)
                                       .replace('[__CLUSTER_NAMES__]', this_name_prompts['l3_names_prompt'])),
            }

            this_init_pred = try_assign_labels(system_prompt=this_system_prompts["init_system_prompt"],
                                               caption_prompt=post_rule_description,
                                               candidate_lyst=s5_hrchy_labels[rule]['init_names'],
                                               llm=llm,
                                               max_tries=max_tries)

            this_l1_pred   = try_assign_labels(system_prompt=this_system_prompts["l1_system_prompt"],
                                               caption_prompt=post_rule_description,
                                               candidate_lyst=s5_hrchy_labels[rule]['l1_names'],
                                               llm=llm,
                                               max_tries=max_tries)

            this_l2_pred   = try_assign_labels(system_prompt=this_system_prompts["l2_system_prompt"],
                                               caption_prompt=post_rule_description,
                                               candidate_lyst=s5_hrchy_labels[rule]['l2_names'],
                                               llm=llm,
                                               max_tries=max_tries)

            this_l3_pred   = try_assign_labels(system_prompt=this_system_prompts["l3_system_prompt"],
                                               caption_prompt=post_rule_description,
                                               candidate_lyst=s5_hrchy_labels[rule]['l3_names'],
                                               llm=llm,
                                               max_tries=max_tries)

            this_image_entry['s6_init_labels'][rule] = this_init_pred
            this_image_entry['s6_l1_labels'][rule]   = this_l1_pred
            this_image_entry['s6_l2_labels'][rule]   = this_l2_pred
            this_image_entry['s6_l3_labels'][rule]   = this_l3_pred


        wandb.log({
            "image_id":  this_image_id
        })

        if knob_debug and this_image_id >= 1:
            break
    return s4_answers


def wandb_table(run):
    cols = ['image_id', 'ground_truth', 'question', 'answer']
    my_table = wandb.Table(columns=cols)
    for i in range(10):
        my_table.add_data(i, 'gt', 'q', 'a')
    run.log({'table_key': my_table})
    run.finish()
