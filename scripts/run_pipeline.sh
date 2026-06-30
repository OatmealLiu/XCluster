#!/usr/bin/env bash
# Run the full X-Cluster pipeline (S1 -> S7) for one dataset with one method.
# This single parameterized script replaces the per-(method x dataset x stage) script forest.
#
# Quickstart with a HuggingFace benchmark (downloads + runs coco4c):
#   python scripts/download_data.py coco4c
#   source configs/coco4c.sh && bash scripts/run_pipeline.sh
#
# Override any variable below via the environment or a config file in configs/.
#
# Requirements: OPENAI_API_KEY (for GPT stages), a LLaVA checkpoint
# (XCLUSTER_LLAVA_PATH, or the HF default), and the data under data/<dataset>/.
set -euo pipefail

METHOD="${METHOD:-caption_hier}"            # see `xcluster --list`
DATASET="${DATASET:-coco4c}"                # coco4c | food4c | clevr4 | action40 | card53 | fruit360
DATA_ROOT="${XCLUSTER_DATA_ROOT:-data}"
DATASET_ROOT="${DATASET_ROOT:-${DATA_ROOT}/${DATASET}}"
IMAGE_FOLDER="${IMAGE_FOLDER:-${DATASET_ROOT}/images}"
IMAGE_ANNO="${IMAGE_ANNO:-${DATASET_ROOT}/annotations.json}"
PROMPTS="${PROMPTS:-prompts/datasets/${DATASET}}"
OUT="${OUT:-outputs/${DATASET}/${METHOD}}"
LLM="${LLM:-gpt-4-turbo-preview}"           # or llama3-8b-instruct, gpt-3.5-turbo, ...
EVAL_MODEL="${EVAL_MODEL:-sbert}"           # sbert | clip | embedding3
TESTING_RULE="${TESTING_RULE:-action}"      # ground-truth criterion to score against
USER_RULE="${USER_RULE:-action}"            # discovered rule to evaluate (inspect S6 output)

run () { echo "+ xcluster --method ${METHOD} --query-mode $1"; \
  xcluster --method "${METHOD}" --query-mode "$1" \
    --dataset-name "${DATASET}" --dataset-root "${DATASET_ROOT}" \
    --image-folder "${IMAGE_FOLDER}" --image-anno-path "${IMAGE_ANNO}" \
    --questions-folder "${PROMPTS}" --answers-folder "${OUT}" --model-llm "${LLM}" "${@:2}"; }

run s1_vlm                 # general image descriptions (VLM)
run s2_llm                 # propose grouping criteria (LLM)
run s2_llm_optimized       # refine/deduplicate criteria
run s3_vlm                 # criterion-conditioned descriptions (VLM)
run s4_llm                 # initial cluster labels (LLM)
run s5_llm                 # cluster-name refinement / hierarchy (LLM)
run s6_llm                 # final assignment (LLM)
run test --testing-rule "${TESTING_RULE}" --user-selected-rule "${USER_RULE}" \
         --testing-model-name "${EVAL_MODEL}"   # evaluation: cACC / NMI / ARI / sACC

echo "Done. Outputs in ${OUT}"
