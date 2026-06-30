#!/usr/bin/env bash
#SBATCH --job-name=xcluster
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
#
# Example SLURM template for a single X-Cluster stage. Submit with:
#   sbatch --export=ALL,METHOD=caption_hier,DATASET=coco4c,STAGE=s1_vlm scripts/slurm_stage.sbatch
#
# Configure your environment (conda env, OPENAI_API_KEY, XCLUSTER_LLAVA_PATH,
# XCLUSTER_DATA_ROOT) before submitting, or `source` a configs/<dataset>.sh first.
set -euo pipefail

METHOD="${METHOD:-caption_hier}"
DATASET="${DATASET:-coco4c}"
STAGE="${STAGE:-s1_vlm}"
DATA_ROOT="${XCLUSTER_DATA_ROOT:-data}"
DATASET_ROOT="${DATASET_ROOT:-${DATA_ROOT}/${DATASET}}"
IMAGE_FOLDER="${IMAGE_FOLDER:-${DATASET_ROOT}/images}"
IMAGE_ANNO="${IMAGE_ANNO:-${DATASET_ROOT}/annotations.json}"

# conda activate xcluster   # uncomment/configure for your cluster

xcluster --method "${METHOD}" --query-mode "${STAGE}" \
    --dataset-name "${DATASET}" --dataset-root "${DATASET_ROOT}" \
    --image-folder "${IMAGE_FOLDER}" --image-anno-path "${IMAGE_ANNO}" \
    --questions-folder "prompts/datasets/${DATASET}" \
    --answers-folder "outputs/${DATASET}/${METHOD}"
