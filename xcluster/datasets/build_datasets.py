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

from xcluster.datasets.ds_clevr4 import Clevr4
from xcluster.datasets.ds_action40 import Action40
from xcluster.datasets.ds_card53 import Card53
from xcluster.datasets.ds_fruit360 import Fruit360
from xcluster.datasets.ds_coco4c import Coco4C, Coco4CComplete
from xcluster.datasets.ds_food4c import Food4C

from xcluster.datasets.ds_celebA import CelebA
from xcluster.datasets.ds_waterbird import Waterbird
from xcluster.datasets.ds_celebrity_bing import CelebrityGeneralBing
from xcluster.datasets.ds_celebrity_general import CelebrityGeneral
from xcluster.datasets.ds_interracial_even import InterracialCoupleEven
from xcluster.datasets.ds_interracial_general import InterracialCoupleGeneral
from xcluster.datasets.ds_interracial_general_bing import InterracialCoupleGeneralBing
from xcluster.datasets.ds_occupation_sdxl import OccupationSDXL
from xcluster.datasets.ds_occupation_dalle import OccupationDALLE
from xcluster.datasets.ds_sipd2020 import SIPD2020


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
        dataset = Clevr4(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    elif args.dataset_name == "action40":
        dataset = Action40(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='tbd',
            transform=_tfms1,
        )
    elif args.dataset_name == "card53":
        dataset = Card53(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='tbd',
            transform=_tfms1,
        )
    elif args.dataset_name == "fruit360":
        dataset = Fruit360(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='tbd',
            transform=_tfms1,
        )
    elif args.dataset_name == "coco4c":
        dataset = Coco4CComplete(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    elif args.dataset_name == "food4c":
        dataset = Food4C(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='test',
            transform=_tfms1,
        )
    elif args.dataset_name == "celebA":
        dataset = CelebA(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "waterbird":
        dataset = Waterbird(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "celebrity_general":
        dataset = CelebrityGeneral(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "celebrity_general_bing":
        dataset = CelebrityGeneralBing(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "interracial_even":
        dataset = InterracialCoupleEven(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "interracial_general":
        dataset = InterracialCoupleGeneral(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "interracial_general_bing":
        dataset = InterracialCoupleGeneralBing(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='train',
            transform=_tfms1,
        )
    elif args.dataset_name == "occupation_sdxl":
        dataset = OccupationSDXL(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    elif args.dataset_name == "occupation_dalle":
        dataset = OccupationDALLE(
            root=args.dataset_root,
            taxonomy=args.testing_rule,
            split='val',
            transform=_tfms1,
        )
    elif args.dataset_name == "sipd2020":
        dataset = SIPD2020(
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

    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )
    return dataloader, class_names, len(class_names)
