import os
import torch
from torchvision import datasets
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import pathlib
import random
import shutil
from copy import deepcopy

from xcluster.datasets.ds_clevr4 import Clevr4, RawClevr4
from xcluster.datasets.ds_action40 import RawAction40
from xcluster.datasets.ds_card53 import RawCard53
from xcluster.datasets.ds_fruit360 import RawFruit360
from xcluster.datasets.ds_coco4c import RawCoco4CComplete
from xcluster.datasets.ds_food4c import RawFood4C

from xcluster.datasets.ds_celebA import RawCelebA
from xcluster.datasets.ds_waterbird import RawWaterbird
from xcluster.datasets.ds_celebrity_bing import RawCelebrityGeneralBing
from xcluster.datasets.ds_celebrity_general import RawCelebrityGeneral
from xcluster.datasets.ds_interracial_even import RawInterracialCoupleEven
from xcluster.datasets.ds_interracial_general import RawInterracialCoupleGeneral
from xcluster.datasets.ds_interracial_general_bing import RawInterracialCoupleGeneralBing
from xcluster.datasets.ds_occupation_sdxl import RawOccupationSDXL
from xcluster.datasets.ds_occupation_dalle import RawOccupationDALLE
from xcluster.datasets.ds_sipd2020 import RawSIPD2020


imagenet_mean = (0.485, 0.456, 0.406)
imagenet_std = (0.229, 0.224, 0.225)

_tfms1 = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        lambda image: image.convert("RGB"),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=imagenet_mean,
            std=imagenet_std
        ),
])

_tfms2 = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        lambda image: image.convert("RGB"),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        ),
])


def build_dataset(args):
    if args.dataset_name == "clevr4":
        dataset = RawClevr4(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    elif args.dataset_name == "action40":
        dataset = RawAction40(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='tbd',
            transform=_tfms1,
        )
    elif args.dataset_name == "card53":
        dataset = RawCard53(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='tbd',
            transform=_tfms1,
        )
    elif args.dataset_name == "fruit360":
        dataset = RawFruit360(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='tbd',
            transform=_tfms1,
        )
    elif args.dataset_name == "coco4c":
        dataset = RawCoco4CComplete(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    elif args.dataset_name == "food4c":
        dataset = RawFood4C(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='test',
            transform=_tfms1,
        )
    elif args.dataset_name == "celebA":
        dataset = RawCelebA(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "waterbird":
        dataset = RawWaterbird(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "celebrity_general":
        dataset = RawCelebrityGeneral(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "celebrity_general_bing":
        dataset = RawCelebrityGeneralBing(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "interracial_even":
        dataset = RawInterracialCoupleEven(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "interracial_general":
        dataset = RawInterracialCoupleGeneral(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "interracial_general_bing":
        dataset = RawInterracialCoupleGeneralBing(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "occupation_sdxl":
        dataset = RawOccupationSDXL(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    elif args.dataset_name == "occupation_dalle":
        dataset = RawOccupationDALLE(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    elif args.dataset_name == "sipd2020":
        dataset = RawSIPD2020(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    else:
        raise NotImplementedError

    if args.dataset_name in ["celebrity_general", "celebrity_general_bing", "interracial_even", "interracial_general",
                             "interracial_general_bing", "occupation_sdxl", "occupation_dalle", "sipd2020"]:
        class_names = ["no names"]
    else:
        class_names = dataset.all_taxonomies[args.testing_rule]
    return dataset, class_names, len(class_names)
