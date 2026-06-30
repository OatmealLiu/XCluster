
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
from collections import OrderedDict, defaultdict, Counter
from termcolor import colored
from copy import deepcopy

from xcluster.core.misc import *

from xcluster.agents.language.gpts.gpts import GPTS
from xcluster.agents.fileios import *

from xcluster.core.post_processers import postprocess_caption, deduplicate_list


def propose_rules(args, knob_debug=False):
    def postprocess_answers(raw_answers):
        answers = raw_answers.split("*")
        results = []
        for answ in answers:
            answ = answ.strip()
            if len(answ) >= 3: results.append(answ)
        return results


    def dummy_post(t):
        return t

    llm = GPTS(model="gpt-4-turbo", temperature=args.temperature_llm)

    s1_answers   = load_json(os.path.join(args.answers_folder, args.answers_file_s1))
    s2_questions = load_txt(os.path.join(args.questions_folder, args.questions_file_s2))

    first_s1_example = next(iter(s1_answers.values()))

    num_images = len(s1_answers)
    vlm_model_name = first_s1_example["s1_general_description"][0]["model_id"]
    llm_model_name = llm.get_model_name()


    s2_answers = defaultdict(dict)
    for s1_entry in first_s1_example["s1_general_description"]:
        s1_id = str(s1_entry["question_id"])
        s2_answers[s1_id]['s1_sense'] = s1_entry["question_sense"]
        s2_answers[s1_id]['s1_prompt'] = s1_entry["prompt"]
        s2_answers[s1_id]['model_id_vlm'] = vlm_model_name
        s2_answers[s1_id]['model_id_llm'] = llm_model_name
        s2_answers[s1_id]['num_images'] = num_images
        s2_answers[s1_id]['num_rules'] = args.num_rules
        s2_answers[s1_id]['s2_answers'] = []


    for s1_id, pool_entry in s2_answers.items():
        clrprint(10 * "==")
        clrprint("---> Discovering Rules from the s1 prompt {}[{}]: {} ".format(s1_id,
                                                                                pool_entry['s1_sense'],
                                                                                pool_entry['s1_prompt']))
        clrprint(10 * "==")


        this_s1_collection     = [dummy_post(img_entry["s1_general_description"][0]["text"])
                                  for img_entry in s1_answers.values()]

        num_chunks             = math.ceil(len(this_s1_collection) / 500)
        chunked_s1_collections = [get_chunk(this_s1_collection, num_chunks, k) for k in range(num_chunks)]

        for achunk_caption in chunked_s1_collections:
            achunk_caption_prompt = "\n".join(
                ["Image {}: {}".format(i + 1, text)
                 for i, text in enumerate(achunk_caption)]
            )

            this_s2_prompt = (s2_questions
                              .replace("[__CAPTIONINGS__]", achunk_caption_prompt)
                              .replace("[__NUM_RULES__]", str(20)))

            this_s2_answers = llm.infer(this_s2_prompt)
            this_s2_answers = postprocess_answers(this_s2_answers)

            pool_entry['s2_answers'].extend(this_s2_answers)

            clrprint('')
            clrprint(10 * "--")
            clrprint("|Q{}|:\n{}".format(str(s1_id), this_s2_prompt))
            clrprint("|A{}|:\n{}".format(str(s1_id), this_s2_answers))
            clrprint(10 * "--")
            clrprint('')

        pool_entry['s2_answers'] = deduplicate_list(pool_entry['s2_answers'])

    total_used_token = llm.get_used_tokens()
    clrprint(f"---> s2 Discovery of clustering rules completed. Total used tokens = {total_used_token}")
    return s2_answers


def optimize_rules_pool(args, knob_debug=False):
    '''
    :param args: config
    :param knob_debug: knob to tune for debuging
    :return: a dict contains key "Rules Pool" with the value of a list of discovered pools
    '''

    def postprocess_answers(text):
        pattern = r'\*\*([^*]+)\*\*'

        matches = re.findall(pattern, text)

        matches = [m.replace(":", "") for m in matches]
        return matches

    llm = GPTS(model="gpt-4-turbo", temperature=args.temperature_llm)

    s2_answers   = load_json(os.path.join(args.answers_folder, args.answers_file_s2))
    s2_optimize_prompt = load_txt(os.path.join(args.questions_folder, args.questions_file_s2_optimize))

    init_rules_pool = []
    for sub_pool in s2_answers.values():
        init_rules_pool.extend(sub_pool['s2_answers'])

    init_rules_pool   = deduplicate_list(init_rules_pool)
    init_rules_prompt = "\n".join(
        ["* Criteria {}: {}".format(m+1, rule) for m, rule in enumerate(init_rules_pool)]
    )
    s2_optimize_prompt = s2_optimize_prompt.replace("[__INIT_RULES__]", init_rules_prompt)

    clrprint(s2_optimize_prompt, c='green')

    s2_optimization_answers = llm.infer(s2_optimize_prompt)
    clrprint(s2_optimization_answers, c='green')

    optimized_rules_pool = postprocess_answers(s2_optimization_answers)

    clrprint("--->S2 Rules Pool Optimization completed.")
    clrprint("--->The Rules Pool now are:")
    clrprint(optimized_rules_pool, c='blue')

    pseudo_optimized_pool = [
        1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22
    ]

    return {'initial pool': init_rules_pool,
            'Raw Response': s2_optimization_answers,
            'optimized pool': optimized_rules_pool}


def generate_rule_prompts(args, optimized_results):
    def postprocess_answers(raw_answers):
        cleaned_answers = raw_answers.replace('Prompt:', '').replace('prompt:', '').strip().lower()
        cleaned_answers = cleaned_answers.replace("*", '').replace('"', '').strip()
        return cleaned_answers

    llm = GPTS(model="gpt-4-turbo", temperature=args.temperature_llm)

    rule_centric_template = """
Hi. I am a machine learning researcher. I am using a captioning model (LLaVA) to describe a specific aspect of images, 
such as the Activity Type or Environment Setting of an image. I will give you one specific aspect (criteria), then I 
want you to help me design and generate a good prompt for the captioning model to let it focus and only describe that 
specific aspect of images.

This is the aspect that interests me when describing this image: {}

Please respond with only the designed and generated prompt, formatted as "* Prompt: YOUR ANSWER". Your response:
"""
    prompted_pool = defaultdict()
    for rule in optimized_results['optimized pool']:
        raw_answer          = llm.infer(rule_centric_template.format(rule))
        cleaned_answer      = postprocess_answers(raw_answer)
        prompted_pool[rule] = cleaned_answer

    optimized_results['prompted pool'] = prompted_pool
    return optimized_results


def user_pick_rules(args, knob_debug=False):
    def ask_yes_no():
        response = input(
            "Would you like to stop the program or I can propose some criteria again? (yes/no): ").strip().lower()
        return response

    picked_results = None
    satisfied = False
    while not satisfied:
        optimized_results = optimize_rules_pool(args, knob_debug=False)
        prompted_results  = generate_rule_prompts(args, optimized_results)

        clrprint("Hi there! Here is a list of clustering criteria you can follow to group your imgaes:",
                 c='cyan')

        for index, criteria in enumerate(prompted_results['optimized pool'], start=1):
            clrprint(f"\t* Criteria {index}: {criteria}", c='cyan')

        clrprint(
            "\nPlease enter the index number of the criteria you want to use to group your images, "
            "separated by commas (e.g., 1, 3, 5):",
            c='cyan')

        selection = input()
        selected_indices = [int(x.strip()) for x in selection.split(',')]
        selected_rules = [prompted_results['optimized pool'][i - 1]
                          for i in selected_indices if 0 < i <= len(prompted_results['optimized pool'])]

        clrprint("\nHere is your selected criteria:", c='cyan')
        for index, criteria in enumerate(selected_rules, start=1):
            clrprint(f"\t* Criteria {index}: {criteria}", c='cyan')

        response = ask_yes_no()
        if response == "yes":
            print("Cool. I will save your picked answers.")
            prompted_results['picked pool'] = selected_rules
            prompted_results['picked pool'] = {selection: prompted_results['prompted pool'][selection]
                                               for selection in selected_rules}
            picked_results = deepcopy(prompted_results)
            satisfied = True
        else:
            print("Cool. Let's try it again...")

    return picked_results
