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

from xcluster.agents.vision.llava.bot import LLaVA
from xcluster.agents.vision.llava.utils import disable_torch_init
from xcluster.agents.language.gpts.gpts import GPTS
from xcluster.agents.fileios import *

from xcluster.agents.embedding.clip import CLIP
from xcluster.agents.embedding.sbert import SBERT
from xcluster.agents.embedding.embedding3 import Embedding3Model
from xcluster.agents.embedding.dino import DINO

from xcluster.datasets.build_datasets import build_dataset
from xcluster.core.metrics import test_clustering, test_semantic_accuracy
from xcluster.core.post_processers import postprocess_caption, deduplicate_list
from sklearn.cluster import KMeans, DBSCAN

import nltk
from nltk.corpus import wordnet
import torch.nn as nn
import torch
from copy import deepcopy
from torch.nn import functional as F

from xcluster.agents.embedding.clip import CLIP

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

action_gts = {
    'action':
        ['phoning', 'looking through a microscope', 'climbing', 'pushing a cart', 'rowing a boat',
         'smoking', 'brushing teeth', 'gardening', 'jumping', 'drinking',
         'cooking', 'writing on a book', 'cutting vegetables', 'using a computer', 'cutting trees',
         'playing guitar', 'waving hands', 'fixing a bike', 'applauding', 'cleaning the floor'],
    'location':
        ['residential area', 'natural environment', 'urban area or city street',
         'sports facility', 'store or market', 'office or workplace',
         'restaurant or dining area', 'educational institution', 'public event or gathering'],
    'mood':
        ['adventurous', 'focused', 'joyful', 'relaxed'],
}


card_gts = {
        'suit':
            ['diamonds', 'clubs', 'hearts', 'spades', 'joker'],
        'rank':
            ['ace', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'jack', 'king', 'queen',
             'no rank'],
        'color':
            ['red', 'black', 'white', 'gold', 'green', 'blue', 'purple', 'joker'],
    }

clevr_gts = {
        'color':
            ["gray", "red", "blue", "green", "brown",
             "purple", "cyan", "yellow", "pink", "orange"],
        'texture':
            ["rubber", "metal", "checkered", "emojis", "wave",
             "brick", "star", "circles", "zigzag", "chessboard"],
        'count':
            ["1", "2", "3", "4", "5",
             "6", "7", "8", "9", "10"],
        'shape':
            ["cube", "sphere", "monkey", "cone", "torus",
             "star", "teapot", "diamond", "gear", "cylinder"]
    }

coco_gts = {
        'action':
            [
                'repairing a toilet',
                'playing volleyball',
                'playing guitar',
                'haircutting',
                'cutting a cigar',
                'kayaking',
                'applauding',
                'tying a tie',
                'playing basketball',
                'washing dishes',
                'gardening',
                'texting messages',
                'repairing a car',
                'peeing',
                'cleaning the floor',
                'writing on a book',
                'feeding a horse',
                'singing',
                'baking',
                'hiking',
                'smoking',
                'riding an elephant',
                'pouring liquid',
                'waving hands',
                'swimming',
                'meditating',
                'fixing a bike',
                'cutting vegetables',
                'walking a dog',
                'reading a book',
                'celebrating',
                'queuing',
                'cutting a cake',
                'brushing teeth',
                'playing soccer',
                'jumping',
                'snowboarding',
                'playing',
                'touching animals',
                'pushing a cart',
                'watching tv',
                'rowing a boat',
                'taking photos',
                'running',
                'flying a kite',
                'riding a horse',
                'playing video games',
                'holding up an umbrella',
                'throwing a frisbee',
                'lying down',
                'riding a bike',
                'drinking',
                'cooking',
                'phoning',
                'chatting',
                'skiing',
                'driving',
                'surfing',
                'skateboarding',
                'playing baseball',
                'playing tennis',
                'using a computer',
                'posing',
                'eating',
                'not visible',
            ],
        'location':
            [
                'amusement or theme park',
                'healthcare facility',
                'virtual or digital space',
                'educational institution',
                'industrial area',
                'historical landmark',
                'public event or gathering',
                'store or market',
                'underground or enclosed space',
                'transportation hub',
                'zoo',
                'water body',
                'office or workplace',
                'park or recreational area',
                'restaurant or dining area',
                'sports facility',
                'natural environment',
                'urban area or city street',
                'residential area',
                'not visible',
            ],
        'mood':
            [
                'anxious',
                'sombre',
                'contemplative',
                'suspenseful',
                'serene',
                'nostalgic',
                'inspired',
                'whimsical',
                'romantic',
                'mysterious',
                'melancholic',
                'chaotic',
                'humorous',
                'vibrant',
                'peaceful',
                'energetic',
                'focused',
                'joyful',
                'relaxed',
                'adventurous',
                'not visible',
             ],
        'time_of_day_or_lighting_conditions':
            [
                'evening',
                'afternoon',
                'night',
                'morning',
                'indoor lighting',
                'midday',
                'not visible',
            ],
    }

food_gts = {
        'food_type':
            [
                'apple pie',
                'baby back ribs',
                'baklava',
                'beef carpaccio',
                'beef tartare',
                'beet salad',
                'beignets',
                'bibimbap',
                'bread pudding',
                'breakfast burrito',
                'bruschetta',
                'caesar salad',
                'cannoli',
                'caprese salad',
                'carrot cake',
                'ceviche',
                'cheesecake',
                'cheese plate',
                'chicken curry',
                'chicken quesadilla',
                'chicken wings',
                'chocolate cake',
                'chocolate mousse',
                'churros',
                'clam chowder',
                'club sandwich',
                'crab cakes',
                'creme brulee',
                'croque madame',
                'cup cakes',
                'deviled eggs',
                'donuts',
                'dumplings',
                'edamame',
                'eggs benedict',
                'escargots',
                'falafel',
                'filet mignon',
                'fish and chips',
                'foie gras',
                'french fries',
                'french onion soup',
                'french toast',
                'fried calamari',
                'fried rice',
                'frozen yogurt',
                'garlic bread',
                'gnocchi',
                'greek salad',
                'grilled cheese sandwich',
                'grilled salmon',
                'guacamole',
                'gyoza',
                'hamburger',
                'hot and sour soup',
                'hot dog',
                'huevos rancheros',
                'hummus',
                'ice cream',
                'lasagna',
                'lobster bisque',
                'lobster roll sandwich',
                'macaroni and cheese',
                'macarons',
                'miso soup',
                'mussels',
                'nachos',
                'omelette',
                'onion rings',
                'oysters',
                'pad thai',
                'paella',
                'pancakes',
                'panna cotta',
                'peking duck',
                'pho',
                'pizza',
                'pork chop',
                'poutine',
                'prime rib',
                'pulled pork sandwich',
                'ramen',
                'ravioli',
                'red velvet cake',
                'risotto',
                'samosa',
                'sashimi',
                'scallops',
                'seaweed salad',
                'shrimp and grits',
                'spaghetti bolognese',
                'spaghetti carbonara',
                'spring rolls',
                'steak',
                'strawberry shortcake',
                'sushi',
                'tacos',
                'takoyaki',
                'tiramisu',
                'tuna tartare',
                'waffles',
             ],
        'food_cuisine':
            [
                'japanese',
                'indian',
                'american',
                'greek',
                'spanish',
                'mexican',
                'italian',
                'vietnamese',
                'canadian',
                'korean',
                'chinese',
                'middle eastern',
                'french',
                'thai',
                'general',
            ],
        'course':
            [
                'appetizer',  'main course', 'side dish', 'dessert', 'breakfast',
            ],
        'dietary_preference':
            [
                'omnivore', 'vegan', 'vegetarian', 'gluten free',
            ],
    }

fruit_gts = {
        "color":
            ['red and yellow',
             'black',
             'yellow and green and organge',
             'yellow',
             'purple and green and red',
             'orange',
             'green',
             'red and yellow and green',
             'red',
             'red and green',
             'pink',
             'brown',
             'yellow and green',
             'brown and yellow and orange and red',
             'red and yellow and green and purple and orange'],
        "species":
            ['cherry',
             'cherry and strawberries',
             'raspberry',
             'strawberry',
             'pear',
             'kachi',
             'salak',
             'tomato',
             'apples and pears',
             'physalis',
             'apple and apricot and peach and peach(flat) and pomegranate pear and plum',
             'apple and grape',
             'apples and peaches',
             'cherries and strawberries',
             'mango',
             'pomegranate',
             'grape and pear and mandarine',
             'dates',
             'plums and pears',
             'mangos and bananas',
             'lychee',
             'chestnut',
             'banana',
             'raspberry and apple',
             'apple',
             'lime',
             'peach',
             'huckleberry',
             'kiwi',
             'cactus fruits',
             'cocos and kiwi and orange and dates and salak and plum and tamarilo and maracuja',
             'cocos',
             'tangelo',
             'apple and apricot and peach and peach(flat) and pomegranate and pear and plum'],
    }


def measure_cluster_quality(encoder, list_gts, list_preds):
    K = len(list_gts)

    feat_gts   = encoder.encode_text(list_gts)
    feat_preds = encoder.encode_text(list_preds)

    similarity = feat_gts @ feat_preds.T

    top1_matches = similarity.argmax(dim=1)

    top1_scores = similarity[range(K), top1_matches]


    S = top1_scores.mean()
    return S


if __name__ == '__main__':
    """
    This evaluation methods is not very good. 
    Because it does not consider the number of noisy clusters
    """
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset-root', type=str, default=os.environ.get("XCLUSTER_DATA_ROOT", "data"))

    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    args.device = device

    encoder = CLIP(model_size='ViT-L/14', device=device)


    results_list = [
        "warehouse_output_h_grouper_retrieval/action40/s2_answered_action40_rules_hrchy_tagged.json",
        "warehouse_output_h_grouper_retrieval/card53/s2_answered_card53_rules_hrchy_tagged.json",
        "warehouse_output_h_grouper_retrieval/clevr4/s2_answered_clevr4_rules_hrchy_tagged.json",
        "warehouse_output_h_grouper_retrieval/coco4c/s2_answered_coco4c_rules_hrchy_tagged.json",
        "warehouse_output_h_grouper_retrieval/food4c/s2_answered_food4c_rules_hrchy_tagged.json",
        "warehouse_output_h_grouper_retrieval/fruit360/s2_answered_fruit360_rules_hrchy_tagged.json",
    ]

    eval_gts = fruit_gts
    eval_preds = load_json(
        results_list[-1]
    )

    for level_key in ['l2_tags', 'l1_tags', 'l3_tags']:
        S1 = measure_cluster_quality(encoder, eval_gts['species'],       eval_preds["hrchy tagged pool"]["Fruit Type"][level_key])
        S2 = measure_cluster_quality(encoder, eval_gts['color'],     eval_preds["hrchy tagged pool"]["Color Palette"][level_key])



        clrprint("="*66)
        clrprint(f"-------- {level_key} --------")
        clrprint("S1 : {}".format(S1*100))
        clrprint("S2 : {}".format(S2*100))
        clrprint("="*66)
