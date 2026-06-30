
import argparse
import os
import random
import numpy as np
from copy import deepcopy
import torch
import torch.nn.functional as F
from collections import defaultdict
from tqdm import tqdm
from torch.utils.data import DataLoader
from termcolor import colored

from sklearn.cluster import KMeans, DBSCAN
from xcluster.core.metrics import test_clustering, test_semantic_accuracy, classification_acc

from xcluster.datasets.build_datasets import build_dataset
from xcluster.agents.embedding.clip import CLIP
from xcluster.agents.embedding.dino import DINO
from xcluster.agents.embedding.sbert import SBERT
from xcluster.agents.embedding.embedding3 import Embedding3Model

from xcluster.agents.fileios import *
from xcluster.core.misc import *
import faiss


def build_kmeans_classifier(args, test_data, encoder, n_clusters):
    clrprint("---> Generating kmeans classifier")

    total_image_embeddings = []

    for idx, (images, label) in tqdm(enumerate(test_data)):
        images = images.to(args.device)
        image_embeddings = encoder.encode_image(images)

        total_image_embeddings.append(image_embeddings.cpu().numpy())

    total_image_embeddings = np.concatenate(total_image_embeddings)

    km = KMeans(n_clusters=n_clusters, max_iter=300, n_init='auto', init='k-means++', algorithm='lloyd')
    km.fit(total_image_embeddings)
    return km


@torch.no_grad()
def eval_random(args, dataloader, gt_class_names, gt_num_clusters):
    clrprint("[Benchmarking on {} w/ Rule={}]: Random Choice method w/ {} {}"
             .format(args.dataset_name, args.testing_rule, args.model_name, args.model_size))

    if args.testing_model_name == 'clip':
        sacc_calculator = CLIP(model_size=args.testing_model_size, device=args.device)
    elif args.testing_model_name == 'embedding3':
        sacc_calculator = Embedding3Model(model_size=args.testing_model_size, device=args.device)
    else:
        sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)

    total_preds  = np.array([])
    total_labels = np.array([])

    total_pred_names  = []
    total_label_names = []

    for batch_idx, (images, labels, fnames) in enumerate(tqdm(dataloader)):
        labels = labels.to(args.device)
        prediction = torch.zeros(labels.shape).to(args.device, dtype=torch.int32)
        for i in range(len(prediction)):
            prediction[i] += random.randint(0, gt_num_clusters-1)

        names_prediction = [str(gt_class_names[pred_idx]) for pred_idx in prediction]


        total_preds = np.append(total_preds, prediction.cpu().numpy())
        total_pred_names.extend(names_prediction)
        total_labels = np.append(total_labels, labels.cpu().numpy())
        names_label  = [str(gt_class_names[gt_idx]) for gt_idx in labels]
        total_label_names.extend(names_label)

    results = {}

    results['acc_clustering'], results['nmi_clustering'], results['ari_clustering'] = test_clustering(total_preds,
                                                                                                      total_labels)

    results['acc_semantic_similarity'] = test_semantic_accuracy(pred_names=total_pred_names,
                                                                gt_names=total_label_names,
                                                                encoder=sacc_calculator,
                                                                template=None)
    return results


@torch.no_grad()
def eval_upper(args, encoder, dataloader, gt_class_names, gt_num_clusters, template='a photo of {}'):
    clrprint("[Benchmarking on {} w/ Rule={}]: Upper-bound method w/ {} {}"
             .format(args.dataset_name, args.testing_rule, args.model_name, args.model_size))

    if args.testing_model_name == 'clip':
        sacc_calculator = CLIP(model_size=args.testing_model_size, device=args.device)
    elif args.testing_model_name == 'embedding3':
        sacc_calculator = Embedding3Model(model_size=args.testing_model_size, device=args.device)
    else:
        sacc_calculator = SBERT(model_size=args.testing_model_size, device=args.device)

    gt_classifier = encoder.encode_text([template.format(str(cname)) for cname in gt_class_names])

    total_preds  = np.array([])
    total_labels = np.array([])

    total_pred_names  = []
    total_label_names = []

    acc_top1 = classification_acc(num_classes=gt_num_clusters, top_k=1, device=args.device)

    for batch_idx, (images, labels, fnames) in enumerate(tqdm(dataloader)):
        images = images.to(args.device)
        labels = labels.to(args.device)

        img_embeddings = encoder.encode_image(images)

        similarity = img_embeddings @ gt_classifier.T
        acc_clip_ = acc_top1(similarity, labels)

        prediction = similarity.argmax(dim=1)
        names_prediction = [str(gt_class_names[pred_idx]) for pred_idx in prediction]


        total_preds = np.append(total_preds, prediction.cpu().numpy())
        total_pred_names.extend(names_prediction)
        total_labels = np.append(total_labels, labels.cpu().numpy())
        names_label  = [str(gt_class_names[gt_idx]) for gt_idx in labels]
        total_label_names.extend(names_label)

    results = {'acc_classification': acc_top1.compute().item()}

    results['acc_clustering'], results['nmi_clustering'], results['ari_clustering'] = test_clustering(total_preds,
                                                                                                      total_labels)

    results['acc_semantic_similarity'] = test_semantic_accuracy(pred_names=total_pred_names,
                                                                gt_names=total_label_names,
                                                                encoder=sacc_calculator,
                                                                template=None)
    return results


@torch.no_grad()
def eval_lower(args, encoder, dataloader, gt_class_names, gt_num_clusters):
    clrprint("[Benchmarking on {} w/ Rule={}]: Lower-bound method w/ {} {}"
             .format(args.dataset_name, args.testing_rule, args.model_name, args.model_size))
    
    km_classifier = build_kmeans_classifier(args, dataloader, encoder, gt_num_clusters)

    total_preds  = np.array([])
    total_labels = np.array([])

    for batch_idx, (images, labels, fnames) in enumerate(tqdm(dataloader)):
        images = images.to(args.device)
        labels = labels.to(args.device)

        image_embeddings = encoder.encode_image(images)
        image_embeddings = image_embeddings.cpu().numpy()

        prediction = km_classifier.predict(image_embeddings)

        total_preds = np.append(total_preds, prediction)
        total_labels = np.append(total_labels, labels.cpu().numpy())

    results = {}
    results['acc_clustering'], results['nmi_clustering'], results['ari_clustering'] = test_clustering(total_preds,
                                                                                                      total_labels)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='X-Cluster', formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        "--benchmark-mode", type=str,
        default="upper",
        choices=["upper", "lower", "random", "ours"])
    parser.add_argument(
        '--dataset-root',
        type=str,
        default=os.environ.get("XCLUSTER_DATA_ROOT", "data"))
    parser.add_argument(
        "--dataset-name", type=str,
        default="action40",
        choices=["clevr4", "action40", "card53", "fruit360"])
    parser.add_argument(
        "--testing-rule", type=str,
        default="action",
        choices=[
            "color", "texture", "count", "shape",
            "action", "location", "mood",
            "card_type", "suit", "rank", "color",
            "species", "color",
        ])
    parser.add_argument(
        "--model-name", type=str,
        default="clip",
        choices=["dino", "dinov2", "clip", "open_clip"])
    parser.add_argument(
        "--model-size", type=str,
        default="ViT-B/32",
        choices=[
            "dino_vits16", "dino_vits8", "dino_vitb16", "dino_vitb8",
            "dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14",
            "ViT-B/32", "ViT-B/16", "ViT-L/14",
        ])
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
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16)
    parser.add_argument(
        '--num-workers',
        type=int,
        default=8)
    parser.add_argument(
        '--seed',
        type=int,
        default=10)
    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    args.device = device

    seed_everything(args.seed)

    clrprint(args)

    dataloader, gt_class_names, gt_num_clusters = build_dataset(args)

    if args.benchmark_mode == "upper" and args.model_name in ['clip', 'open_clip']:
        encoder = CLIP(model_size=args.model_size, device=args.device)

        results = eval_upper(args, encoder, dataloader, gt_class_names, gt_num_clusters, template='a photo of {}')

        clrprint('--------------------------------------------------------',             c='green')
        clrprint(f'       UB Testing Results w. {args.model_name} w. {args.model_size}', c='green')
        clrprint('--------------------------------------------------------',             c='green')

        clrprint("> Clustering results: cacc= {:.2f} , nmi= {:.2f} , ari= {:.2f} "
                 .format(100*results['acc_clustering'], 100*results['nmi_clustering'], 100*results['ari_clustering']),
                 c='cyan')

        clrprint("> Semantic similarity accuracy: sacc= {:.2f}"
                 .format(100*results['acc_semantic_similarity']),
                 c='cyan')


        clrprint("> Classification results: acc_top1= {:.2f} "
                 .format(100*results['acc_classification']),
                 c='cyan')

    elif args.benchmark_mode == "lower":
        if args.model_name in ['dino', 'dinov2']:
            encoder = DINO(model_size=args.model_size, device=args.device)
        elif args.model_name in ['clip', 'open_clip']:
            encoder = CLIP(model_size=args.model_size, device=args.device)
        else:
            raise NotImplementedError

        results = eval_lower(args, encoder, dataloader, gt_class_names, gt_num_clusters)

        clrprint('--------------------------------------------------------',             c='green')
        clrprint(f'       LB Testing Results w. {args.model_name} w. {args.model_size}', c='green')
        clrprint('--------------------------------------------------------',             c='green')

        clrprint("> Clustering results: cacc= {:.2f} , nmi= {:.2f} , ari= {:.2f}"
                 .format(100*results['acc_clustering'],  100*results['nmi_clustering'],  100*results['ari_clustering']),
                 c='cyan')

    elif args.benchmark_mode == "random":
        encoder = CLIP(model_size=args.model_size, device=args.device)

        results = eval_random(args, dataloader, gt_class_names, gt_num_clusters)

        clrprint('--------------------------------------------------------', c='green')
        clrprint(f'                   Random Choice',                        c='green')
        clrprint('--------------------------------------------------------', c='green')

        clrprint("> Clustering results: cacc= {:.2f} , nmi= {:.2f} , ari= {:.2f} "
                 .format(100*results['acc_clustering'], 100*results['nmi_clustering'], 100*results['ari_clustering']),
                 c='cyan')

        clrprint("> Semantic similarity accuracy: sacc= {:.2f}"
                 .format(100*results['acc_semantic_similarity']),
                 c='cyan')

    else:
        raise NotImplementedError("I haven't implemented it yet!"
                                  "by Miu")
