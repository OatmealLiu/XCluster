# Models & configuration

X-Cluster is **training-free** and orchestrates off-the-shelf models. None are bundled;
they are downloaded from their hubs or pointed to via local paths / API keys.

## Environment variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `OPENAI_API_KEY` | GPT-based stages, GPT-4V, DALL·E, OpenAI embeddings | *(required for GPT)* |
| `XCLUSTER_LLAVA_PATH` | LLaVA-NeXT checkpoint (local dir or HF repo id) | `liuhaotian/llava-v1.6-mistral-7b` |
| `XCLUSTER_DATA_ROOT` | dataset root | `./data` |
| `XCLUSTER_WORDNET_EMB` | precomputed WordNet CLIP embeddings (tag-based proposer) | `data/wordnet_embedding_clip_l14.npy` |
| `WANDB_ENTITY` / `WANDB_PROJECT` | optional experiment tracking (off by default) | unset / `xcluster` |
| `HF_HOME` | HuggingFace cache location | `~/.cache/huggingface` |

## Model roster (paper configuration)

| Component | Model | Selected by |
|-----------|-------|-------------|
| MLLM (image captions / VQA) | **LLaVA-NeXT-7B** (`liuhaotian/llava-v1.6-mistral-7b`) | `--model-path` / `XCLUSTER_LLAVA_PATH` |
| LLM (criteria & labeling) | **GPT** (`gpt-4-turbo-preview`, `gpt-3.5-turbo`, ...) or **Llama-3.1-8B** | `--model-llm` |
| VQA grouper | **BLIP-2 Flan-T5-XXL** | `--grouper-vqa-model-name` (VQA variants) |
| Image-based proposer | **LLaVA-NeXT-Interleave-7B** | proposer-study |
| Open-vocabulary tagger | **CLIP ViT-L/14** (+ RAM++ for tagging) | `--testing-model-size`, tag-based variants |
| Evaluator embeddings | **Sentence-BERT** (default), CLIP, OpenAI `text-embedding-3` | `--testing-model-name` |

`--model-path` accepts either a local checkpoint directory or a HuggingFace repo id
(auto-downloaded on first use). Local LLMs (Llama-3) and BLIP-2/3 download from HuggingFace
on first run; `gpt-*` models require `OPENAI_API_KEY`. A CUDA GPU is required for the
LLaVA / BLIP / local-LLM stages.
