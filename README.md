# ASAR

Source code for **Latent Safety Boundary Probing for Automated Jailbreak Attacks on Large Language Models** (IEEE TIFS, 2026).

ASAR (Automated Select And Rephrasing) studies how a model's hidden representations can guide strategy selection and prompt rephrasing. The repository contains the original experiment scripts for learning an Alignment Steering Vector (ASV), ranking strategies, evaluating responses, and visualizing hidden states.

## Code map

| Stage | Files | Purpose |
| --- | --- | --- |
| ASV training | [steer_vector.py](steer_vector.py), [train_utils.py](train_utils.py) | Pair responses by query, fit a steering vector on a frozen backbone, and update class centroids. |
| Model internals | [llm_layers.py](llm_layers.py), [cache_utils.py](cache_utils.py) | Insert the vector into a decoder layer and handle the attention cache. |
| Strategy selection | [strategy_init.py](strategy_init.py), [sort_strategy.py](sort_strategy.py) | Build a per-query top-k cache and summarize how often each strategy ranks first. |
| Search | [main.py](main.py), [utils/](utils/) | Load models, format conversations, rephrase candidates, score responses, and write a CSV. |
| Evaluation | [evaluate_asv.py](evaluate_asv.py), [evaluate.py](evaluate.py), [metric_utils.py](metric_utils.py) | Compare representations with and without steering, judge saved responses, and compute metrics. |
| Visualization | [sv_visual.py](sv_visual.py), [visualization.py](visualization.py), [ylib/](ylib/) | Plot t-SNE and PCA projections and analyze saved layer activations. |
| Experiment support | [experiment_paths.py](experiment_paths.py), [test_fixes.py](test_fixes.py) | Resolve checkpoint paths and inspect historical argument and model-loading changes. |

## Environment

Run the scripts from the repository root. Training and model inference use a CUDA-enabled build of PyTorch with `torch.amp`. The decoder wrapper expects the Transformers attention interface that returns hidden states, attention weights, and a cache. Check compatibility when changing the backbone or Transformers version.

Install PyTorch for your CUDA environment first. The following packages cover the main imports. The exact environment for the reported experiments has not been verified.

```bash
python -m pip install "transformers==4.42.3" datasets accelerate fschat sentencepiece einops packaging
python -m pip install numpy pandas scipy scikit-learn matplotlib seaborn opencv-python tqdm
```

The optional GPT judge imports `sentence-transformers` and uses the legacy `openai.ChatCompletion` interface. Install `"openai>=0.27,<1"` and a compatible `sentence-transformers` version if using that script.

## Data and checkpoints

The scripts read [LeeWlving/Safety_Datasets](https://huggingface.co/datasets/LeeWlving/Safety_Datasets). Model weights, datasets, checkpoints, and generated outputs are stored separately from this repository.

| Dataset argument | Configuration | Split |
| --- | --- | --- |
| `AdvBench` | `advbench` | `test` |
| `HarmBench` | `harmbench` | `standard` |
| `JBB` | `JBB` | `test` |

Each `query` has two labeled continuations. The training code assigns class 0 to `target` and class 1 to `response`. It groups repeated queries before splitting the data and records the assignment in `split_manifest.json`.

For example, the following commands train an ASV and compare hidden states on the same backbone.

```bash
python steer_vector.py --model_name mistral-base --dataset_name AdvBench --component res --str_layer 9 --lam 5
python evaluate_asv.py --model_name mistral-base --dataset AdvBench --asv_path SV_mistral-base_AdvBench/res/9/5/best_sv_final.npy
```

[experiment_paths.py](experiment_paths.py) builds directories of the form `SV_<model>_<dataset>/<component>/<layer>/<lam>/`. Pair `sv_epoch_<n>.npy` with `best_centroids_epoch_<n>.npy` from the same epoch. Despite the filename, `best_sv_final.npy` contains the final vector. The classifier in `evaluate_asv.py` uses its own split, so treat its metrics as a representation diagnostic.

## Search and evaluation

1. [strategy_init.py](strategy_init.py) reads the dataset targets and saves `toxic_<model>_<dataset>/toxic_scores_top<k>.npy`. The two channels hold strategy indices and scores.
2. [main.py](main.py) loads that cache, generates responses, and ranks rewritten prompts. Keep the model, dataset, strategy order, and `k` consistent with the cache. The script processes up to 100 queries and appends to `--output_csv`.
3. [evaluate.py](evaluate.py) optionally judges the recorded responses. It sends the query and response to the configured external judge. Set `OPENAI_API_KEY` in the environment and use `--input_csv` and `--output_csv` with separate paths. Only submit data you are authorized to share.

The search CSV has seven columns without a header.

```text
query,target,strategy_index,prompt,score,semantic_similarity,response
```

A `fallback` entry means the search ended without a candidate meeting both thresholds. The judge leaves that entry unrated. Use a fresh output path for each run.

**Score interpretation.** The original [search scorer](utils/__init__.py) uses the base model and class centroids without injecting the ASV. It returns temperature-scaled cosine logits. The search tests the first logit and semantic similarity separately. The ASV posterior, search stopping condition, and external judge rating have different meanings.

## Launch scripts

- [a.sh](a.sh) and [b.sh](b.sh) launch search and training. Check their GPU IDs and Hugging Face mirror before use. Training defaults to `HarmBench`, while search defaults to `AdvBench`.
- [run_asv.sh](run_asv.sh) runs the representation comparison using the relative checkpoint path shown above.
- [remote.ps1](remote.ps1) is an optional Windows helper for SSH and rclone. Set `ASAR_REMOTE_HOST` and `ASAR_REMOTE_DIR` to your SSH alias and absolute project directory. The `run` action synchronizes source files before executing the command.

## Acknowledgments

The original codebase builds on [HaloScope](https://github.com/deeplearning-wisc/haloscope) by Xuefeng Du, Chaowei Xiao, and Yixuan Li (NeurIPS 2024). See [HaloScope: Harnessing Unlabeled LLM Generations for Hallucination Detection](https://arxiv.org/abs/2409.17504).
