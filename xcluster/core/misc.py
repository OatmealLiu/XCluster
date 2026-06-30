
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


def seed_everything(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def tabprint(gt_list, dt_init_list, dt_refined_list):
    header = f"{'Ground Truth':<60} {'Predicted Initial':<60} {'Predicted Refined':<60}"
    clrprint("-" * len(header), c='green')
    clrprint(header, c='green')
    clrprint("-" * len(header), c='green')
    for gt, dt_init, dt_refined in zip(gt_list, dt_init_list, dt_refined_list):
        clrprint(f"{gt:<60} {dt_init:<60} {dt_refined:<60}", c='cyan')


def clrprint(input='', c='yellow'):
    print(colored(input, c))
