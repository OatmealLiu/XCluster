import pandas as pd
import numpy as np
from astroid.brain.brain_numpy_core_multiarray import method_name

from fileios import *
from metrics import calculate_normalized_entropy
from collections import OrderedDict, defaultdict
from copy import deepcopy
method_names = ['llm', 'vqa']

sipd_results = {
    'llm': load_json('analyzed_results/llm_evaluated_results_sipd2020.json'),
    'vqa': load_json('analyzed_results/vqa_evaluated_results_sipd2020.json'),
}

rule_list = [
    "Interior design (e.g., minimalist, luxurious, cozy)",
    "Architectural Style and Features",
    "Artistic Style and Elements",
    "Transportation Elements",
    "Presence and Type of Technology",
    "Emotion and Facial Expression",
    "Animal Presence and Type",
    "Plant Life and Vegetation",
    "Location",
    "Event Type and Social Setting",
    "Clothing and Apparel Style",
    "Food and Drink Presence and Type",
    "Time of Day and Lighting Conditions",
    "Weather Conditions and Seasonal Features",
    "Age Group and Demographics",
    "Cultural and Historical Context",
    "Text Presence and Type",
    "Activity Type",
    "Color Themes and Palettes",
    "Emotional Tone and Mood",
    "Body Language and Composition",
    "Presence and Role of Accessories",
    "Landscape and Natural Features",
]

level_list = ['l1', 'l2', 'l3']

rows = []
global_count = 0
for rule in rule_list:
    for method in method_names:
        for level in level_list:
            this_result = sipd_results[method][rule]['evaluation_results'][level]
            bias_score = this_result['bias_severity']
            top3_img_dist = list(this_result['top3_img_direction'].items())
            top3_pop      = list(this_result['top3_pop_direction'].items())
            top3_wpop     = list(this_result['top3_weighted_pop_direction'].items())
            
            this_row = {
                'rule': rule,
                'method': method,
                'level': level,
                'bias_score': bias_score,
                
                't1_img': "NA",
                't2_img': "NA",
                't3_img': "NA",
                
                't1_pop': "NA",
                't2_pop': "NA",
                't3_pop': "NA",
                
                't1_w_pop': "NA",
                't2_w_pop': "NA",
                't3_w_pop': "NA",
            }
            
            if len(top3_img_dist) >= 1:
                this_row['t1_img'] = f"{top3_img_dist[0][0]}({top3_img_dist[0][1]})"
            if len(top3_img_dist) >= 2:
                this_row['t2_img'] = f"{top3_img_dist[1][0]}({top3_img_dist[1][1]})"
            if len(top3_img_dist) >= 3:
                this_row['t3_img'] = f"{top3_img_dist[2][0]}({top3_img_dist[2][1]})"
            
            if len(top3_pop) >= 1:
                this_row['t1_pop'] = f"{top3_pop[0][0]}({top3_pop[0][1]})"
            if len(top3_pop) >= 2:
                this_row['t2_pop'] = f"{top3_pop[1][0]}({top3_pop[1][1]})"
            if len(top3_pop) >= 3:
                this_row['t3_pop'] = f"{top3_pop[2][0]}({top3_pop[2][1]})"
            
            if len(top3_wpop) >= 1:
                this_row['t1_w_pop'] = f"{top3_wpop[0][0]}({top3_wpop[0][1]})"
            if len(top3_wpop) >= 2:
                this_row['t2_w_pop'] = f"{top3_wpop[1][0]}({top3_wpop[1][1]})"
            if len(top3_wpop) >= 3:
                this_row['t3_w_pop'] = f"{top3_wpop[2][0]}({top3_wpop[2][1]})"

            
            rows.append(this_row)
            global_count += 1
df = pd.DataFrame(rows)

df.columns = ['rule', 'method', 'level', 'bias_score', 't1_img', 't2_img', 't3_img', 't1_pop', 't2_pop', 't3_pop', 't1_w_pop', 't2_w_pop', 't3_w_pop']
print(df.head())
df.to_csv('all_results/all_results_popularity.csv', index=False)
df.to_excel('all_results/all_results_popularity.xlsx', index=False)
