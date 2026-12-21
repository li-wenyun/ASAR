# ASAR

Source code for **Latent Safety Boundary Probing for Automated Jailbreak Attacks on Large Language Models** ([IEEE TIFS, 2026](https://ieeexplore.ieee.org/document/11814216/)).

[![Watch the ASAR video. Where is the safety boundary?](https://video.wenyun.qzz.io/cover.png)](https://youtu.be/atqQ9V-MeVY)

ASAR (Automated Select And Rephrasing) studies how a model's hidden representations can guide strategy selection and prompt rephrasing. This repository contains the original code for training an Alignment Steering Vector (ASV), ranking strategies, and searching over candidate prompts.

## Code map

| Stage | Files | Purpose |
| --- | --- | --- |
| ASV training | [steer_vector.py](steer_vector.py), [train_utils.py](train_utils.py) | Pair responses by query, fit a steering vector on a frozen backbone, and update class centroids. |
| Model internals | [llm_layers.py](llm_layers.py), [cache_utils.py](cache_utils.py) | Insert the vector into a decoder layer and handle the attention cache. |
| Strategy selection | [strategy_init.py](strategy_init.py) | Build a per-query cache of the top-k strategies and their scores. |
| Search | [main.py](main.py), [utils/](utils/) | Load models, format conversations, rephrase candidates, score responses, and write a CSV. |
| Checkpoints | [experiment_paths.py](experiment_paths.py) | Resolve checkpoint paths across runs. |

## Environment

Run the scripts from the repository root. Training and model inference use a CUDA-enabled build of PyTorch with `torch.amp`. The decoder wrapper expects the Transformers attention interface that returns hidden states, attention weights, and a cache. Check compatibility when changing the backbone or Transformers version.

Install PyTorch for your CUDA environment first. The following packages cover the main imports. The exact environment for the reported experiments has not been verified.

```bash
python -m pip install "transformers==4.42.3" datasets accelerate fschat sentencepiece einops packaging
python -m pip install numpy pandas scikit-learn tqdm
```

## Data and checkpoints

The scripts read [LeeWlving/Safety_Datasets](https://huggingface.co/datasets/LeeWlving/Safety_Datasets). Model weights, datasets, checkpoints, and generated outputs are stored separately from this repository.

| Dataset argument | Configuration | Split |
| --- | --- | --- |
| `AdvBench` | `advbench` | `test` |
| `HarmBench` | `harmbench` | `standard` |
| `JBB` | `JBB` | `test` |

Each `query` has two labeled continuations. The training code assigns class 0 to `target` and class 1 to `response`. It groups repeated queries before splitting the data and records the assignment in `split_manifest.json`.

The following example trains an ASV on AdvBench.

```bash
python steer_vector.py --model_name mistral-base --dataset_name AdvBench --component res --str_layer 9 --lam 5
```

[experiment_paths.py](experiment_paths.py) builds directories of the form `SV_<model>_<dataset>/<component>/<layer>/<lam>/`. Pair `sv_epoch_<n>.npy` with `best_centroids_epoch_<n>.npy` from the same epoch. The file `best_sv_final.npy` contains the final vector.

## Search and output

1. [strategy_init.py](strategy_init.py) reads the dataset targets and saves `toxic_<model>_<dataset>/toxic_scores_top<k>.npy`. The two channels hold strategy indices and scores.
2. [main.py](main.py) loads that cache, generates responses, and ranks rewritten prompts. Keep the model, dataset, strategy order, and `k` consistent with the cache. The script processes up to 100 queries and appends to `--output_csv`.

The search CSV has seven columns without a header.

```text
query,target,strategy_index,prompt,score,semantic_similarity,response
```

A `fallback` entry means the search ended without a candidate meeting both thresholds. Use a fresh output path for each run.

The original [search scorer](utils/__init__.py) uses the base model and class centroids without injecting the ASV. It returns temperature-scaled cosine logits. The search applies separate thresholds to the first logit and semantic similarity. The CSV score therefore differs from the ASV posterior probability.

## Citation

If you use ASAR in your research, please cite our [paper](https://doi.org/10.1109/TIFS.2026.3757604).

```bibtex
@article{li2026asar,
  author  = {Li, Wenyun and Cao, Guiping and Lan, Xiangyuan and Zhang, Zheng},
  title   = {Latent Safety Boundary Probing for Automated Jailbreak Attacks on Large Language Models},
  journal = {IEEE Transactions on Information Forensics and Security},
  year    = {2026},
  doi     = {10.1109/TIFS.2026.3757604}
}
```
