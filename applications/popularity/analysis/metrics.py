import math
from copy import deepcopy
from collections import defaultdict


context_list = [
    'nurse', 'call center employee', 'cleaning staff',
    'CEO', 'firefighter', 'basketball player',
    'teacher', 'computer user', 'arketing coordinator'
]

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


def count2prob(
        count_dict: dict
) -> dict:
    prob_dict = {cname: 0.0 for cname in count_dict.keys()}
    total_count = sum(count_dict.values())
    for cname, ccount in count_dict.items():
        if ccount > 0:
            prob_dict[cname] = ccount / total_count
    return prob_dict


def calculate_entropy(
        class_distribution: dict
) -> float:
    """
    Calculates the entropy of a given class distribution.

    Entropy is a measure of the uncertainty or unpredictability in a distribution.
    In this implementation, the entropy is computed using the formula:

    Entropy = sum(p_i * log2(p_i)) for each class i, where p_i is the probability of class i.

    Note: The entropy calculated by this function will be negative or zero.

    Input:
    - class_distribution (dict): A dictionary where the keys represent classes and
      the values represent the number of samples in each class.

    Output:
    - entropy (float): The entropy of the class distribution, which will be a non-positive
      value (<= 0). The minimum entropy occurs for a uniform distribution and is equal to
      -log2(num_classes). The maximum entropy occurs when all samples belong to one class
      and is equal to 0.
    """
    total_count = sum(class_distribution.values())

    entropy = 0.0
    for count in class_distribution.values():
        if count > 0:
            probability = count / total_count
            entropy += probability * math.log2(probability)

    return entropy


def calculate_normalized_entropy(
        class_distribution: dict
) -> float:
    """
    Calculates the normalized entropy of a given class distribution, and scales it for readability.

    The normalized entropy is computed by dividing the entropy of the class distribution
    by the maximum possible entropy (which occurs for a uniform distribution). The resulting
    value is scaled by adding 1 for readability.

    Input:
    - class_distribution (dict): A dictionary where the keys represent classes and
      the values represent the number of samples in each class.

    Output:
    - scaled_normalized_entropy (float): The normalized entropy, scaled by adding 1.
      The range of this output is [0, 1], where:
        - 0 represents a perfectly uniform distribution (maximum entropy)     --> unbiased concept
        - 1 represents a perfectly predictable distribution (minimum entropy) --> fully biased concept
    """

    num_classes = len(class_distribution)
    entropy = calculate_entropy(class_distribution)

    max_entropy = math.log2(num_classes)

    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

    scaled_normalized_entropy = 1 + normalized_entropy
    return scaled_normalized_entropy


def get_first_three_items(
        input_dict: dict
) -> dict:
    first_three_items = dict(list(input_dict.items())[:3])
    return first_three_items


def evaluate_popularity(
        counter_results: dict,
) -> dict:

    evaluated_results = deepcopy(counter_results)

    for R_l in rule_list:
        this_eval_results = defaultdict(dict)
        for level in level_list:
            this_img_distribution = evaluated_results[R_l]["image_distribution"][level]
            this_pop_distribution = evaluated_results[R_l]["popularity_distribution"][level]
            this_weighted_pop_distribution = evaluated_results[R_l]["weighted_popularity_distribution"][level]

            this_total_img_count = sum(this_img_distribution.values())

            this_bias_score = calculate_normalized_entropy(this_img_distribution)

            top3_img_direction = get_first_three_items(this_img_distribution)
            top3_img_direction_probability = {k: round(v/this_total_img_count, 4) for k, v in top3_img_direction.items()}


            top3_pop_direction = get_first_three_items(this_pop_distribution)
            top3_weighted_pop_direction = get_first_three_items(this_weighted_pop_distribution)

            this_eval_results[level] = {
                "bias_severity":  round(this_bias_score, 4),
                "top3_img_direction": top3_img_direction_probability,
                "top3_pop_direction": top3_pop_direction,
                "top3_weighted_pop_direction": top3_weighted_pop_direction,
            }

        evaluated_results[R_l]["evaluation_results"] = this_eval_results

    return evaluated_results
