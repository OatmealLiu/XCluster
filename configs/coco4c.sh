# Example config for the COCO-4c benchmark (HuggingFace: Oatmealliu/coco4c).
#   python scripts/download_data.py coco4c          # -> data/coco4c
#   source configs/coco4c.sh && bash scripts/run_pipeline.sh
export DATASET=coco4c
export METHOD=caption_hier                 # main method (multi-granularity caption-based)
export DATASET_ROOT=data/coco4c
export IMAGE_FOLDER=data/coco4c/val2017
export IMAGE_ANNO=data/coco4c/coco4c_val_annots_complete.json
export LLM=gpt-4-turbo-preview             # or llama3-8b-instruct (paper's local LLM)
export EVAL_MODEL=sbert
export TESTING_RULE=action                 # one of: action | location | mood | time_of_day_or_lighting_conditions
export USER_RULE=action                    # discovered rule to score (inspect S6 output)
# export XCLUSTER_LLAVA_PATH=/path/to/llava-v1.6-mistral-7b   # or HF id (default)
# Paths assume the HF repo layout; see docs/DATA.md if your download differs.
