<!-- PROJECT LOGO -->
<p align="center">
  <h1 align="center"><img src="figures/icon1.png" width="256"></h1>
  <h1 align="center">
    <img src="figures/icon2.png" alt="Logo" style="height: 50px; vertical-align: middle; margin-right: 5px;">
    Organizing Unstructured Image Collections using Natural Language
  </h1>
  <p align="center">
    <a href="https://oatmealliu.github.io/"><strong>Mingxuan Liu</strong></a> ·
    <a href="https://zhunzhong.site/"><strong>Zhun Zhong</strong></a> ·
    <a href="https://lijunrio.github.io/junli/"><strong>Jun Li</strong></a> ·
    <a href="https://giannifranchi.github.io/"><strong>Gianni Franchi</strong></a> ·
    <a href="https://roysubhankar.github.io/"><strong>Subhankar Roy</strong></a> ·
    <a href="https://scholar.google.ca/citations?user=xf1T870AAAAJ&hl=en"><strong>Elisa Ricci</strong></a>
  </p>
  <h3 align="center">
    <a href="https://arxiv.org/abs/2410.05217">ArXiv</a> |
    <a href="https://oatmealliu.github.io/xcluster.html">Project Page</a> |
    <a href="https://huggingface.co/datasets/Oatmealliu/coco4c">COCO-4c Dataset</a> |
    <a href="https://huggingface.co/datasets/Oatmealliu/food4c">Food-4c Dataset</a>
  </h3>
</p>

<p align="center"><img src="figures/teaser_cvpr_v3.png" alt="X-Cluster teaser" width="100%"></p>

> **TL;DR** — We study **Open-ended Semantic Multiple Clustering (OpenSMC)** and introduce
> **𝒳-Cluster** (*eXploratory Clustering*): a training-free framework that automatically
> **discovers multiple grouping criteria** (e.g. *Activity*, *Location*, *Mood*) from a large
> unlabeled image collection in natural language, and **groups images into interpretable
> semantic clusters** under each criterion — *with no human priors*.

---

## Overview

X-Cluster treats **text as a reasoning proxy** and runs in two stages:

1. **Criteria Proposer** — discovers a pool of natural-language grouping criteria over the
   *entire* collection. Three designs:
   - **Caption-based** (main): an MLLM captions each image, an LLM reasons jointly over the captions.
   - **Tag-based**: an open-vocabulary tagger assigns WordNet tags, an LLM aggregates them.
   - **Image-based**: images are stitched into grids and read directly by a multi-image MLLM.
2. **Semantic Grouper** — for each criterion, discovers clusters and assigns every image at
   **three granularities** (coarse / mid / fine). Three designs:
   - **Caption-based** (main): criterion-conditioned captions → Multi-granularity Group Assignment (LLM).
   - **Image/VQA-based**: a VQA model answers a criterion-specific question per image.
   - **Tag/Retrieval-based**: CLIP image↔text retrieval against generated category names.

The pipeline is exposed as **seven sequential stages** (`--query-mode`): `s1_vlm → s2_llm →
s2_llm_optimized → s3_vlm → s4_llm → s5_llm → s6_llm → test`. See [`docs/USAGE.md`](docs/USAGE.md).

## Installation

```bash
conda create -n xcluster python=3.10 -y && conda activate xcluster
pip install --upgrade pip
pip install -e .                                    # core dependencies
pip install git+https://github.com/openai/CLIP.git  # OpenAI CLIP (tagger / CLIP evaluation)
```

Optional extras: `pip install -e ".[generation]"` (T2I image generation), `".[tagging]"`
(RAM++), `".[analysis]"` (plots), `".[quantization]"` (8/4-bit or LoRA LLaVA),
`".[datasets-extra]"`. Python 3.10 + a CUDA GPU are recommended.

## Models & keys

X-Cluster orchestrates off-the-shelf models — see [`docs/MODELS.md`](docs/MODELS.md) for the
exact checkpoints and environment variables. In short:

| Role | Default | Env var |
|------|---------|---------|
| MLLM (captions/VQA) | `llava-v1.6-mistral-7b` (LLaVA-NeXT-7B) | `XCLUSTER_LLAVA_PATH` |
| LLM (reasoning/labeling) | GPT (`--model-llm`) or local Llama-3.1-8B | `OPENAI_API_KEY` |
| VQA grouper | BLIP-2 Flan-T5-XXL | — |
| Evaluator embeddings | Sentence-BERT / CLIP ViT-L/14 | — |
| Data root | `./data` | `XCLUSTER_DATA_ROOT` |
| W&B (optional) | disabled | `WANDB_ENTITY`, `WANDB_PROJECT` |

```bash
export OPENAI_API_KEY=sk-...          # required for GPT-based stages
export XCLUSTER_DATA_ROOT=/path/data  # optional (default ./data)
```

## Quickstart

```bash
# 1. Download a benchmark from HuggingFace (COCO-4c or Food-4c):
python scripts/download_data.py coco4c        # -> data/coco4c
#    (equivalently: huggingface-cli download Oatmealliu/coco4c --repo-type dataset --local-dir data/coco4c)

# 2. Run the full S1->S7 pipeline for that dataset+method via its config:
source configs/coco4c.sh && bash scripts/run_pipeline.sh

# Or invoke a single stage directly via the launcher:
xcluster --method caption_hier --query-mode s1_vlm --dataset-name coco4c \
    --dataset-root data/coco4c --image-folder data/coco4c/val2017 \
    --image-anno-path data/coco4c/coco4c_val_annots_complete.json

xcluster --list                       # show all method variants
xcluster --method caption_hier --help # full argument set for a method
```

The two benchmarks introduced in the paper are on the Hub
([🤗 coco4c](https://huggingface.co/datasets/Oatmealliu/coco4c),
[🤗 food4c](https://huggingface.co/datasets/Oatmealliu/food4c)); other datasets
you provide under `data/` per [`docs/DATA.md`](docs/DATA.md).

## Applications

Code for the paper's three applications is under `applications/`:
- **`t2i_bias/`** — discovering biases in text-to-image models (DALL·E-3 / SDXL occupation portraits).
- **`celeba/`** — face-attribute clustering on CelebA.
- **`popularity/`** — analyzing what makes social-media images popular.

## Repository structure

```
xcluster/            installable package
  core/              shared utilities (metrics, post-processing)
  agents/            model wrappers (LLaVA, BLIP-2/3, GPT-4V, GPT, Llama-3, CLIP, SBERT, RAM++, ...)
  datasets/          dataset loaders
  methods/           pipeline variants: caption_{flat,hier,hier_single}, vqa_{flat,hier}, retrieval_{flat,hier}
  evaluation/        clustering-quality metrics & bounds
  cli.py             unified `xcluster` launcher
applications/        t2i_bias / celeba / popularity
prompts/             prompt templates — datasets/<ds>/ and variants/<variant>/  (verbatim)
scripts/             run_pipeline.sh, slurm_stage.sbatch, launch.py
configs/  docs/
```

## Citation

```bibtex
@inproceedings{liu2026organizing,
  title={Organizing unstructured image collections using natural language},
  author={Liu, Mingxuan and Zhong, Zhun and Li, Jun and Franchi, Gianni and Roy, Subhankar and Ricci, Elisa},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={8907--8918},
  year={2026}
}
```

## Acknowledgements

The vision-language backbone code under `xcluster/agents/vision/llava/` is adapted from
[LLaVA](https://github.com/haotian-liu/LLaVA); the tagging module under
`xcluster/agents/tagging/ram/` from [Recognize Anything (RAM++)](https://github.com/xinyu1205/recognize-anything).
This project is released under the [Apache 2.0 License](LICENSE).
