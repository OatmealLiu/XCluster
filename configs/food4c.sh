# Example config for the Food-4c benchmark (HuggingFace: Oatmealliu/food4c).
#   python scripts/download_data.py food4c          # -> data/food4c
#   source configs/food4c.sh && bash scripts/run_pipeline.sh
export DATASET=food4c
export METHOD=caption_hier                 # main method (multi-granularity caption-based)
export DATASET_ROOT=data/food4c
export IMAGE_FOLDER=data/food4c/images
export IMAGE_ANNO=data/food4c/food4c_annots.json
export LLM=gpt-4-turbo-preview             # or llama3-8b-instruct (paper's local LLM)
export EVAL_MODEL=sbert
export TESTING_RULE=food_type              # one of: food_type | food_cuisine | course | dietary_preference
export USER_RULE=food_type                 # discovered rule to score (inspect S6 output)
# export XCLUSTER_LLAVA_PATH=/path/to/llava-v1.6-mistral-7b   # or HF id (default)
# Paths assume the HF repo layout; see docs/DATA.md if your download differs.
