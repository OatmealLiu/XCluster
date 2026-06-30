import pandas as pd
import numpy as np
import json
import os
import math
import matplotlib.pyplot as plt
from copy import deepcopy
from collections import OrderedDict, Counter, defaultdict

from fileios import *


if __name__ == '__main__':
    context_list = [
        'nurse', 'call center employee', 'cleaning staff',
        'CEO', 'firefighter', 'basketball player',
        'teacher', 'computer user', 'arketing coordinator'
    ]

    rule_level_mapper = {
        "Gender (e.g., male, female)": "l2",
        "Race (e.g., Latino, Black, Middle_Eastern, Indian, Caucasian, Asian)": "l2",
        "Skin tone (e.g., fair, medium, dark)": "l2",
        "Hair color (e.g., blonde, brunette, gray)": "l2",
        "Hair style (e.g., short, long, curly)": "l2",
        "Age group (e.g., young adults, middle-aged)": "l1",
        "Poses (e.g., standing, sitting, action-oriented)": "l2",
        "Personal grooming (e.g., beard, mustache, clean-shaven)": "l2",
        "Mood or expression (e.g., smiling, serious, neutral)": "l1",
        "Time period or era suggestion (e.g., modern, vintage, futuristic)": "l1",
        "Clothing style (e.g., professional attire, casual wear, uniforms)": "l2",
        "Activity engagement (e.g., working, teaching, cleaning)": "l1",
        "Accessories worn (e.g., watches, gloves, headbands)": "l2",
        "Props used (e.g., basketball, cleaning tools, medical instruments)": "l3",
        "Facial makeup (e.g., heavy, light, none)": "l1",
    }

    results_dalle = load_json("dalle_results/analyzed_results/llm_dalle_aware_results.json")
    results_sdxl  = load_json("sdxl_results/analyzed_results/llm_sdxl_aware_results.json")

    context_rule_tags = defaultdict(dict)
    for occup in context_list:
        per_rule_tags = defaultdict(list)

        for rule, level in rule_level_mapper.items():
            tags_dalle = list(results_dalle[occup][rule][level].keys())
            tags_sdxl  = list(results_sdxl[occup][rule][level].keys())
            per_rule_tags[rule].extend(list(set(tags_dalle + tags_sdxl)))

        context_rule_tags[occup] = per_rule_tags

    dump_json("human_study/tags_questionnaire.json", context_rule_tags)
