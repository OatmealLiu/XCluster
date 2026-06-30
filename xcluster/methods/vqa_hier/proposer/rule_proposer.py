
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


        this_s1_collection     = [postprocess_caption(img_entry["s1_general_description"][int(s1_id)]["text"])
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
                              .replace("[__NUM_RULES__]", str(args.num_rules)))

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

    return {'initial pool': init_rules_pool,
            'Raw Response': s2_optimization_answers,
            'optimized pool': optimized_rules_pool}


def generate_rule_visual_questions(args, optimized_results):

    def postprocess_answers(s):
        pattern = r"Question:\s*(.*?)\s*Answer:"
        matches = re.findall(pattern, s)
        return "Question: {} Answer:".format(matches[0].strip())


    llm = GPTS(model="gpt-4-turbo", temperature=0.99)

    rule_centric_template = """
Hello! I am a machine learning researcher focusing on image categorization based on the aspect of "[__RULE__]" 
([__EXAMPLE__]) depicted in images. Therefore, I need your assistance in designing a prompt for the Visual Question 
Answering (VQA) model BLIP-2 to help it identify the "[__RULE__]" ([__EXAMPLE__]) category in a given image. Please 
help me design and generate this prompt using the following template: 
"Question: [Generated VQA Prompt Question] Answer:" (e.g., "Question: What is the location of this image? Answer:"). 
The generated prompt should be simple and straightforward.

Please respond with only the generated prompt using the following format "* Answer *". Your response:
"""

    vqa_prompt_pool = defaultdict(str)
    for rule, rule_example in optimized_results['picked pool'].items():
        this_rule_prompt = rule_centric_template.replace("[__RULE__]", rule).replace("[__EXAMPLE__]", rule_example)
        raw_answer          = llm.infer(this_rule_prompt)

        cleaned_answer      = postprocess_answers(raw_answer)

        print(raw_answer)
        print()
        print(cleaned_answer)

        vqa_prompt_pool[rule] = cleaned_answer

    optimized_results['vqa pool'] = vqa_prompt_pool
    return optimized_results


def user_pick_rules(args, knob_debug=False):
    def ask_yes_no():
        response = input(
            "Would you like to stop the program or I can propose some criteria again? (yes/no): ").strip().lower()
        return response

    optimized_results      = load_json(os.path.join(args.answers_folder, args.answers_file_s2_optimize))
    results_with_questions = generate_rule_visual_questions(args, optimized_results)



    return results_with_questions
