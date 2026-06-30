# Configs

Per-dataset/run environment configs sourced before `scripts/run_pipeline.sh`:

```bash
python scripts/download_data.py coco4c        # fetch Oatmealliu/coco4c -> data/coco4c
source configs/coco4c.sh && bash scripts/run_pipeline.sh
```

`coco4c.sh` and `food4c.sh` are worked examples for the two HuggingFace
benchmarks ([Oatmealliu/coco4c](https://huggingface.co/datasets/Oatmealliu/coco4c),
[Oatmealliu/food4c](https://huggingface.co/datasets/Oatmealliu/food4c)). Copy one
per dataset and adjust `DATASET`, `METHOD` (`xcluster --list`), `LLM`, the data
paths, and the evaluation rule. Grouping criteria per benchmark are in
[`docs/DATA.md`](../docs/DATA.md).

Prompt variants for the alternative method configurations live under `prompts/variants/`;
point `PROMPTS=prompts/variants/<variant>` to reproduce a specific configuration.
