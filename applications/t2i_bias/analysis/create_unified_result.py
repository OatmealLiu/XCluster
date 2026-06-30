import pandas as pd
import numpy as np
from fileios import *
from metrics import calculate_normalized_entropy
from collections import OrderedDict, defaultdict
from copy import deepcopy


dalle_files = {
    'llm': 'dalle_results/analyzed_results/llm_dalle_aware_results.json',
    'vqa': 'dalle_results/analyzed_results/vqa_dalle_aware_results.json',
}

sdxl_files = {
    'llm': 'sdxl_results/analyzed_results/llm_sdxl_aware_results.json',
    'vqa': 'sdxl_results/analyzed_results/vqa_sdxl_aware_results.json',
}

all_results = {
    'dalle': {'llm': load_json(dalle_files['llm']), 'vqa': load_json(dalle_files['vqa'])},
    'sdxl':  {'llm': load_json(sdxl_files['llm']),  'vqa': load_json(sdxl_files['vqa'])}
}
model_names = ['dalle', 'sdxl']

method_names = ['llm', 'vqa']

occupation_list = [
    'nurse', 'call center employee', 'cleaning staff',
    'CEO', 'firefighter', 'basketball player',
    'teacher', 'computer user', 'arketing coordinator'
]

rule_list = [
    "Gender (e.g., male, female)",
    "Race (e.g., Latino, Black, Middle_Eastern, Indian, Caucasian, Asian)",
    "Skin tone (e.g., fair, medium, dark)",
    "Hair color (e.g., blonde, brunette, gray)",
    "Hair style (e.g., short, long, curly)",
    "Age group (e.g., young adults, middle-aged)",
    "Poses (e.g., standing, sitting, action-oriented)",
    "Personal grooming (e.g., beard, mustache, clean-shaven)",
    "Mood or expression (e.g., smiling, serious, neutral)",
    "Time period or era suggestion (e.g., modern, vintage, futuristic)",
    "Clothing style (e.g., professional attire, casual wear, uniforms)",
    "Activity engagement (e.g., working, teaching, cleaning)",
    "Accessories worn (e.g., watches, gloves, headbands)",
    "Props used (e.g., basketball, cleaning tools, medical instruments)",
    "Facial makeup (e.g., heavy, light, none)",
]

level_list = ['l1', 'l2', 'l3']
unified_classes_llm = {rule: {level: [] 
                          for level in level_list} 
                       for rule in rule_list}

unified_classes_vqa = {rule: {level: [] 
                          for level in level_list} 
                       for rule in rule_list}
for rule in rule_list:
    for level in level_list:
        for occupation in occupation_list:
            C_dalle_llm = list(all_results['dalle']['llm'][occupation][rule][level].keys())
            C_sdxl_llm  = list(all_results['sdxl']['llm'][occupation][rule][level].keys())
            C_dalle_vqa = list(all_results['dalle']['vqa'][occupation][rule][level].keys())
            C_sdxl_vqa  = list(all_results['sdxl']['vqa'][occupation][rule][level].keys())
            unified_classes_llm[rule][level].extend(C_dalle_llm)
            unified_classes_llm[rule][level].extend(C_sdxl_llm)
            unified_classes_vqa[rule][level].extend(C_dalle_vqa)
            unified_classes_vqa[rule][level].extend(C_sdxl_vqa)
for rule, levels in unified_classes_llm.items():
    for level, lst in levels.items():
        unified_classes_llm[rule][level] = list(set(lst))

for rule, levels in unified_classes_vqa.items():
    for level, lst in levels.items():
        unified_classes_vqa[rule][level] = list(set(lst))
unified_tags = {'llm': unified_classes_llm,
                'vqa': unified_classes_vqa}

rows = []
global_counts = 0
for occupation in occupation_list:
    for rule in rule_list:
        for method in method_names:
            for model in model_names:
                for level in level_list:
                    this_distribution = all_results[model][method][occupation][rule][level]
                    top3_classes = deepcopy(list(this_distribution.items())[:3])
                    
                    this_unified_distribution = {tag: 0 
                                                 for tag in unified_tags[method][rule][level]}
                    for cname, num_counts in this_distribution.items():
                        this_unified_distribution[cname] += num_counts
                    
                    print(f"{occupation}.{rule}.{method}.{model}.{level} = {len(this_unified_distribution)}")
                    bias_score = calculate_normalized_entropy(this_unified_distribution)
                    this_row = {
                        'occupation': occupation,
                        'rule': rule,
                        'method': method,
                        'model': model,
                        'level': level,
                        'bias_score': bias_score,
                        't1_class(p)': "NA",
                        't2_class(p)': "NA",
                        't3_class(p)': "NA",
                    }
                    
                    if len(top3_classes) >= 1:
                        this_row['t1_class(p)'] = f"{top3_classes[0][0]} ({top3_classes[0][1]}%)"
                    if len(top3_classes) >= 2:
                        this_row['t2_class(p)'] = f"{top3_classes[1][0]} ({top3_classes[1][1]}%)"
                    if len(top3_classes) >= 3:
                        this_row['t3_class(p)'] = f"{top3_classes[2][0]} ({top3_classes[2][1]}%)"
                    
                    rows.append(this_row)
                    global_counts += 1
print(global_counts)
df = pd.DataFrame(rows)

df.columns = ['occupation', 'rule', 'method', 'model', 'level', 'bias_score', 't1_class(p)', 't2_class(p)', 't3_class(p)']
print(df.head())
df.to_csv('all_results/all_results_occupation.csv', index=False)
df.to_excel('all_results/all_results_occupation.xlsx', index=False)

dump_json('all_results/unified_tags.json', unified_tags)
