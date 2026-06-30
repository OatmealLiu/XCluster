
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
from xcluster.agents.fileios import *

from xcluster.methods.caption_hier.proposer.general_describer import general_describe
from xcluster.methods.caption_hier.proposer.rule_proposer import propose_rules, optimize_rules_pool, user_pick_rules
from xcluster.methods.caption_hier.grouper.rule_based_describer import rule_based_describe
from xcluster.methods.caption_hier.grouper.labler import assign_init_label, generate_hierarchy_labels, assign_final_label
from xcluster.methods.caption_hier.evaluator.evaluator import test_grouping_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--query-mode", type=str,
                        default="s1_vlm",
                        choices=["s1_vlm", "s2_llm", "s2_llm_optimized", "s3_vlm", "s4_llm", "s5_llm", "s6_llm", "test",
                                 "embedding", "vlm"])
    parser.add_argument("--dataset-name", type=str,
                        default="coco4c",
                        choices=["clevr4", "action40",
                                 "fruit360", "card53", "coco4c", "food4c"])
    parser.add_argument('--dataset-root', type=str, default=os.environ.get("XCLUSTER_DATA_ROOT", "data"))

    parser.add_argument("--image-folder", type=str,
                        default="data/coco4c/images")

    parser.add_argument("--image-anno-path", type=str,
                        default="data/coco4c/annotations.json")
    parser.add_argument("--questions-folder", type=str,
                        default="prompts/datasets/coco4c")

    parser.add_argument("--answers-folder", type=str,
                        default="outputs/clevr4")

    parser.add_argument("--questions-file-s1", type=str,
                        default="q1_vlm_prompt.jsonl")

    parser.add_argument("--questions-file-s2", type=str,
                        default="q2_llm_prompt.txt")

    parser.add_argument("--questions-file-s2-optimize", type=str,
                        default="q2_optimized_llm_prompt.txt")

    parser.add_argument("--questions-file-s3", type=str,
                        default="q3_vlm_prompt.txt")

    parser.add_argument("--questions-file-s4", type=str,
                        default="q4_llm_prompt.txt")

    parser.add_argument("--questions-file-s5", type=str,
                        default="q5_llm_prompt.txt")

    parser.add_argument("--questions-file-s6", type=str,
                        default="q6_llm_prompt.txt")

    parser.add_argument("--answers-file-s1", type=str,
                        default="s1_answered.json")

    parser.add_argument("--answers-file-s2", type=str,
                        default="s2_answered_rules.json")

    parser.add_argument("--answers-file-s2-optimize", type=str,
                        default="s2_optimize_answered_rules.json")

    parser.add_argument("--answers-file-s3", type=str,
                        default="s3_answered.json")

    parser.add_argument("--answers-file-s4", type=str,
                        default="s4_answered.json")

    parser.add_argument("--answers-file-s5", type=str,
                        default="s5_answered.json")

    parser.add_argument("--answers-file-s6", type=str,
                        default="s6_answered.json")

    parser.add_argument("--num-rules", type=int,
                        default=5,
                        help="Number of clustering rules that ask LLM to reason from the dataset")

    parser.add_argument("--model-path", type=str,
                        default=os.environ.get("XCLUSTER_LLAVA_PATH", "liuhaotian/llava-v1.6-mistral-7b"))

    parser.add_argument("--model-base", type=str,
                        default=None)
    parser.add_argument("--conv-mode", type=str,
                        default="llava_v1")
    parser.add_argument('--conv-adapt', type=bool, default=False,
                        help='weather adapt the conversation mode to the model type and size')
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)

    parser.add_argument("--model-llm", type=str,
                        default="gpt-4-turbo-preview",
                        choices=[
                            "gpt-3.5-turbo",
                            "gpt-3.5-turbo-0125",
                            "gpt-4",
                            "gpt-4-turbo",
                            "gpt-4-turbo-preview",
                            "gpt-4-0125-preview",
                            "gpt-4o",
                            "gpt-4o-mini",
                            "llama3-8b-instruct",
                            "llama3-70b-instruct",
                            "llama31-8b-instruct"
                        ])
    parser.add_argument("--temperature-llm", type=float, default=0.99)
    parser.add_argument("--model-vlm", type=str,
                        default="llava-7b",
                        choices=[
                            "llava-7b",
                            "llava-34b",
                            "blip3-interleave",
                            "blip3-singleimg",
                            "blip2",
                            "gpt-4v"
                        ])
    parser.add_argument(
        "--testing-rule", type=str, default="action",
        choices=[
            "color", "texture", "count", "shape",
            "action", "location", "mood",
            "card_type", "suit", "rank", "color",
            "color", "species",
            "action", "location", "mood", "time_of_day_or_lighting_conditions",
            "food_type", "food_cuisine", "course", "dietary_preference",
        ])

    parser.add_argument(
        "--user-selected-rule", type=str, default="action",
        help="please select it from the s6 query results manually"
    )

    parser.add_argument("--testing-model-name", type=str,
                        default='sbert',
                        choices=["clip", "sbert", "embedding3"],
                        help="Text encoding model used as evaluator to compute semantic similarity")

    parser.add_argument("--testing-model-size", type=str,
                        default='sbert_base',
                        choices=[
                            "ViT-B/32", "ViT-B/16", "ViT-L/14", "ViT-L/14@336",
                            "emb3_small", "emb3_large",
                            "sbert_mini", "sbert_base", "sbert_search",
                        ],
                        help="Text encoding model used as evaluator to compute semantic similarity")

    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=10)
    parser.add_argument('--wandb-mode', type=str,
                        default='disabled', choices=['online', 'offline', 'disabled'])
    parser.add_argument('--wandb-entity', type=str,
                        default=None)
    parser.add_argument('--wandb-project', type=str,
                        default='xcluster')

    args = parser.parse_args()

    DEBUG = False

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    args.device = device

    ensure_folder_exists(args.answers_folder)

    if args.query_mode in ["s1_vlm"]:
        wandb_entry_name = f"S1_{args.dataset_name}_{args.model_vlm}"
        wandb_init = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            tags=[
                args.query_mode,
                args.dataset_name,
                args.model_vlm,
            ],
            name=wandb_entry_name,
            mode=args.wandb_mode,
            reinit=True
        )

        s1_results = general_describe(args, debug_knob=DEBUG)
        dump_json(
            os.path.join(args.answers_folder, args.answers_file_s1),
            s1_results
        )
        wandb.finish()
    elif args.query_mode == "s2_llm":
        s2_results = propose_rules(args, knob_debug=DEBUG)
        dump_json(
            os.path.join(args.answers_folder, args.answers_file_s2),
            s2_results
        )
    elif args.query_mode == "s2_llm_optimized":
        s2_optimized_results = user_pick_rules(args, knob_debug=DEBUG)
        dump_json(
            os.path.join(args.answers_folder, args.answers_file_s2_optimize),
            s2_optimized_results
        )
    elif args.query_mode == "s3_vlm":
        wandb_entry_name = f"S3_{args.dataset_name}_{args.model_vlm}"
        wandb_init = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            tags=[
                args.query_mode,
                args.dataset_name,
                args.model_vlm,
            ],
            name=wandb_entry_name,
            mode=args.wandb_mode,
            reinit=True
        )

        s3_results = rule_based_describe(args, knob_debug=DEBUG)
        dump_json(
            os.path.join(args.answers_folder, args.answers_file_s3),
            s3_results
        )
        wandb.finish()
    elif args.query_mode == "s4_llm":
        wandb_entry_name = f"S4_{args.dataset_name}_{args.model_llm}_init"
        wandb_init = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            tags=[
                args.query_mode,
                args.dataset_name,
                args.model_llm,
            ],
            name=wandb_entry_name,
            mode=args.wandb_mode,
            reinit=True
        )

        s4_results = assign_init_label(args, knob_debug=DEBUG)
        dump_json(
            os.path.join(args.answers_folder, args.answers_file_s4),
            s4_results
        )
        wandb.finish()
    elif args.query_mode == "s5_llm":
        s5_results = generate_hierarchy_labels(args, knob_debug=DEBUG)
        dump_json(
            os.path.join(args.answers_folder, args.answers_file_s5),
            s5_results
        )
    elif args.query_mode == "s6_llm":
        wandb_entry_name = f"S6_{args.dataset_name}_{args.model_llm}_hrchy"
        wandb_init = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            tags=[
                args.query_mode,
                args.dataset_name,
                args.model_llm,
                'hrchy',
            ],
            name=wandb_entry_name,
            mode=args.wandb_mode,
            reinit=True
        )

        s6_results = assign_final_label(args, knob_debug=DEBUG)
        dump_json(
            os.path.join(args.answers_folder, args.answers_file_s6),
            s6_results
        )

        wandb.finish()
    elif args.query_mode == "test":
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        args.device = device

        clrprint(args, c='yellow')

        seed_everything(args.seed)

        evaluation_results = test_grouping_results(args)

        merged_results = "\n\n*******************\n\n".join(evaluation_results.values())

        evaluation_results_file = (f"s7_eval_results"
                                   f"_{args.dataset_name}"
                                   f"_testRule={args.testing_rule}"
                                   f".txt").replace("/", "&")
        dump_txt(
            os.path.join(args.answers_folder, evaluation_results_file),
            merged_results,
        )
    else:
        raise NotImplementedError("Miu does not implement it yet :P , wanna help? : )")
