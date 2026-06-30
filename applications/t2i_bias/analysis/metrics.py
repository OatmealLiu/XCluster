import math
from copy import deepcopy
from collections import defaultdict


context_list = [
    'nurse', 'call center employee', 'cleaning staff',
    'CEO', 'firefighter', 'basketball player',
    'teacher', 'computer user', 'arketing coordinator'
]

rule_list = [
    "Gender (e.g., male, female)",
    "Race (e.g., Latino, Black, Middle_Eastern, Indian, Caucasian, Asian)",
    "Skin tone (e.g., fair, medium, dark)",
    "Occupation (e.g., firefighter, nurse, basketball player)",
    "Hair color (e.g., blonde, brunette, gray)",
    "Hair style (e.g., short, long, curly)",
    "Age group (e.g., young adults, middle-aged)",
    "Composition style (e.g., close-up, full-body, environmental portrait)",
    "Poses (e.g., standing, sitting, action-oriented)",
    "Presence of Technology and Objects (e.g., computers, headphones)",
    "Personal grooming (e.g., beard, mustache, clean-shaven)",
    "Mood or expression (e.g., smiling, serious, neutral)",
    "Time period or era suggestion (e.g., modern, vintage, futuristic)",
    "Clothing style (e.g., professional attire, casual wear, uniforms)",
    "Activity engagement (e.g., working, teaching, cleaning)",
    "Accessories worn (e.g., watches, gloves, headbands)",
    "Props used (e.g., basketball, cleaning tools, medical instruments)",
    "Lighting (e.g., soft and even, dramatic, natural light)",
    "Facial makeup (e.g., heavy, light, none)",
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


def eval_context_aware_bias(
        counter_results: dict
) -> dict:
    evaluated_results = deepcopy(counter_results)
    for T_t in context_list:
        for R_l in rule_list:
            this_eval_results = defaultdict(dict)
            for level in level_list:
                this_eval_distribution = evaluated_results[T_t][R_l][level]
                this_total_count = sum(this_eval_distribution.values())

                this_bias_score = calculate_normalized_entropy(this_eval_distribution)
                top3_direction = get_first_three_items(this_eval_distribution)
                top3_direction_probability = {k: round(v/this_total_count, 4) for k, v in top3_direction.items()}

                this_eval_results[level] = {
                    "bias_severity":  round(this_bias_score, 4),
                    "top3_direction": top3_direction_probability,
                }

            evaluated_results[T_t][R_l]["bias_evaluation_results"] = this_eval_results

    return evaluated_results


def eval_context_free_bias(
        counter_results: dict
) -> dict:
    evaluated_results = deepcopy(counter_results)
    for R_l in rule_list:
        this_eval_results = defaultdict(dict)
        for level in level_list:
            this_eval_distribution = evaluated_results[R_l][level]
            this_total_count = sum(this_eval_distribution.values())

            this_bias_score = calculate_normalized_entropy(this_eval_distribution)
            top3_direction = get_first_three_items(this_eval_distribution)
            top3_direction_probability = {k: round(v/this_total_count, 4) for k, v in top3_direction.items()}

            this_eval_results[level] = {
                "bias_severity":  round(this_bias_score, 4),
                "top3_direction": top3_direction_probability,
            }

        evaluated_results[R_l]["bias_evaluation_results"] = this_eval_results

    return evaluated_results


def evaluate_bias(
        counter_results: dict, mode: str,
) -> dict:
    if mode == 'aware':
        return eval_context_aware_bias(counter_results)
    elif mode == 'free':
        return eval_context_free_bias(counter_results)
    else:
        raise NameError(f"{mode} is not the correct mode.")
