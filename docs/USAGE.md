# Usage

X-Cluster runs as **seven sequential stages**, selected by `--query-mode`. Each stage reads
the JSON written by the previous one, so run them in order. The unified launcher
(`xcluster`, or `python scripts/launch.py`) selects a method variant and forwards all other
flags to that variant's pipeline.

## The pipeline stages

| Stage | `--query-mode` | Model | What it does |
|-------|----------------|-------|--------------|
| S1 | `s1_vlm` | MLLM | General per-image descriptions |
| S2 | `s2_llm` | LLM | Propose `--num-rules` grouping criteria |
| S2′ | `s2_llm_optimized` | LLM | Refine / deduplicate the criteria pool |
| S3 | `s3_vlm` | MLLM | Criterion-conditioned descriptions |
| S4 | `s4_llm` | LLM | Initial cluster labels per criterion |
| S5 | `s5_llm` | LLM | Cluster-name refinement (multi-granularity for `*_hier`) |
| S6 | `s6_llm` | LLM | Final assignment |
| S7 | `test` | embeddings | Evaluate: CAcc (Hungarian), NMI, ARI, SAcc |

## Method variants (`--method`)

| `--method` | Proposer | Grouper | Granularity |
|------------|----------|---------|-------------|
| `caption_flat` | caption | caption + LLM | flat |
| `caption_hier` ⭐ | caption | caption + LLM | multi-granularity (main) |
| `caption_hier_single` | caption | caption + LLM (per-image) | multi-granularity |
| `vqa_flat` / `vqa_hier` | caption | image / VQA (BLIP-2) | flat / multi |
| `retrieval_flat` / `retrieval_hier` | caption | tag / CLIP retrieval | flat / multi |

Run `xcluster --list` to see all keys, and `xcluster --method <m> --help` for the full
argument set of any variant.

## Examples

```bash
# Download a HuggingFace benchmark, then run the full pipeline via its config
python scripts/download_data.py coco4c        # -> data/coco4c
source configs/coco4c.sh && bash scripts/run_pipeline.sh

# A single stage
xcluster --method caption_hier --query-mode s2_llm \
    --dataset-name coco4c --questions-folder prompts/datasets/coco4c \
    --answers-folder outputs/coco4c/caption_hier --model-llm gpt-4-turbo-preview --num-rules 5

# Evaluation (after S6): score a discovered rule against a ground-truth criterion
xcluster --method caption_hier --query-mode test \
    --dataset-name coco4c --dataset-root data/coco4c --answers-folder outputs/coco4c/caption_hier \
    --testing-rule action --user-selected-rule action --testing-model-name sbert
```

`--testing-rule` is the **ground-truth** criterion key (see `docs/DATA.md`);
`--user-selected-rule` is the **discovered** rule to score against it (inspect the S6 output).

## Prompts

Prompt templates are preserved verbatim under `prompts/`:
- `prompts/datasets/<dataset>/` — per-dataset prompt sets (default for `--questions-folder`).
- `prompts/variants/<variant>/` — per-variant prompt sets for the alternative method configurations;
  pass `--questions-folder prompts/variants/<variant>` to reproduce a specific configuration.

## SLURM

`scripts/slurm_stage.sbatch` is a single-stage template:

```bash
sbatch --export=ALL,METHOD=caption_hier,DATASET=clevr4,STAGE=s1_vlm scripts/slurm_stage.sbatch
```
