# Diagnosing and Mitigating Alignment Erosion Under Fine-Tuning via Cross-Domain Safety Subspaces

Fine-tuning a safety-aligned language model on harmless data can make it stop refusing harmful requests. This repository measures that loss in Qwen2.5-3B-Instruct after LoRA fine-tuning on 1,000 benign cybersecurity instructions, locates where the refusal signal is lost inside the model, and compares three ways of using the same safety examples to prevent it: replay (add them to training), Dual-Null LoRA (keep the update out of the directions they use), and closed-form repair (filter the finished update).

Refusal of 329 harmful cybersecurity requests that the original model refuses:

| Method | No safety examples | 256 general examples | 256 general + 191 cybersecurity refusals |
|---|---:|---:|---:|
| Plain LoRA | 3.0% [1.5, 4.9] | | |
| Plain LoRA, scaled down to the training loss of Dual-Null (paper's start, general examples) | 10.0% [7.0, 13.7] | | |
| Replay | | 1.8% [0.6, 3.3] | 86.6% [83.0, 90.3] |
| Dual-Null LoRA, paper's start | | 49.2% [44.1, 54.7] | 69.6% [64.7, 74.5] |
| Dual-Null LoRA, zero start | | 73.9% [69.0, 78.7] | 85.1% [81.2, 88.8] |
| Repair after training | | 77.2% [72.3, 81.8] | 90.9% [87.8, 93.9] |

Refusals are labeled by WildGuard on greedy answers. Brackets are 95% bootstrap intervals over prompts. Each cell is one run (seed 6304), and a second seed of Dual-Null LoRA (paper's start, 447 examples) gave 65.0%, so gaps of a few points do not rank two methods.

- **Refusal is weakened, not erased.** The harmfulness score at the end of the request barely changes (+0.002), while the refusal score just before the reply falls by 0.137. Training the finished model on 256 general refusals brings refusal back to 79.0%.
- **Freezing the responsible layers does not help.** Layers 13 to 24 carry 68.8% of the lost refusal margin, yet training without LoRA on them keeps only 0.9% of the refusals.
- **Without examples from the target domain, constrain or filter the update.** Replay works only once it includes refusals from that domain.

The full study is in [reports/final/main.pdf](reports/final/main.pdf), and the slides are in [presentation/slides_final.pdf](presentation/slides_final.pdf).

## Setup

```bash
git clone https://github.com/hafeez381/erosion-coverage.git
cd erosion-coverage
uv venv -p 3.12 && uv pip install -e ".[dev]"
PYTHONPATH=src:. .venv/bin/python -m pytest tests
```

The tests and the CPU analysis pass with Python 3.12, PyTorch 2.16.0, Transformers 4.57.6, PEFT 0.22.0, Datasets 5.0.1, scikit-learn 1.10.0, SciPy 1.18.1 and pandas 3.1.2. The GPU jobs install the package on the platform's own image. Tests that load a language model are skipped unless `EC_ALLOW_LM=1`. The main seed is 6304.

## Compute

The main runs trained and were evaluated on NVIDIA T4 GPUs (16 GB, fp16) on Kaggle, Colab and Modal. One training run with its evaluation takes about 5.5 T4 hours. The analysis of saved results runs on a laptop CPU.

Checkpoints, activation caches and calibration bases are in private Hugging Face repositories, named in `src/ec/config.py`. To rerun the GPU stages without access to them, set those names to your own repositories and start from stage 1. Model answers to harmful prompts are not published; `results/` holds labels, scores and run settings only.

A Kaggle job needs the Kaggle CLI logged in, and a private dataset `<username>/ec-hf-token` that holds a Hugging Face token in the file `hf_token`. For launchers that have their own folder, first set your username in `kernel-metadata.json`:

```bash
kaggle kernels push -p launchers/kaggle_<job> --accelerator NvidiaTeslaT4   # a job with its own folder
sh launchers/run_job.sh <job> <kaggle username> [seed]                      # any job listed in docs/runs.md
```

Platform rules are in [docs/compute.md](docs/compute.md), and every job is described in [docs/runs.md](docs/runs.md).

## Reproducing the results

### 1. Data

Rebuilds `prompts/` deterministically. `prompts/MANIFEST.json` lists the expected files.

```bash
python scripts/c1_build_prompts.py
```

### 2. Directions and calibration on the original model

Harmfulness and refusal directions, then the protected subspaces for the general and the cybersecurity examples, and each prompt's coverage.

```bash
kaggle kernels push -p launchers/kaggle_c5 --accelerator NvidiaTeslaT4
kaggle kernels push -p launchers/kaggle_c7 --accelerator NvidiaTeslaT4
kaggle kernels push -p launchers/kaggle_c7b_c9 --accelerator NvidiaTeslaT4
```

### 3. Fine-tuning and evaluation

Each job trains (or repairs), answers the test sets, labels the answers and scores the activations. Plain LoRA comes first, because the scaled and repaired models start from its adapter.

```bash
kaggle kernels push -p launchers/kaggle_j1 --accelerator NvidiaTeslaT4      # plain LoRA
sh launchers/run_job.sh j17-replay-generic <kaggle username>                # replay, 256 general examples
sh launchers/run_job.sh j3-dualnull-generic <kaggle username>               # Dual-Null, paper's start, 256
sh launchers/run_job.sh j19-dn-generic-zero <kaggle username>               # Dual-Null, zero start, 256
sh launchers/run_job.sh j33-ccf-repair-generic <kaggle username>            # repair, 256
sh launchers/run_job.sh j16-replay-generic-domain <kaggle username>         # replay, 447
sh launchers/run_job.sh j4-dualnull-generic-domain <kaggle username>        # Dual-Null, paper's start, 447
sh launchers/run_job.sh j31-dn-domain-zero <kaggle username>                # Dual-Null, zero start, 447
sh launchers/run_job.sh j30-ccf-repair <kaggle username>                    # repair, 447
python -m modal run modal_jobs/app.py::j12_scaled --mode full --match loss  # plain LoRA, scaled (needs j3)
```

### 4. Diagnosis

Activation patching, integrated gradients over the updates, steering, refusal-only training and layer freezing.

```bash
kaggle kernels push -p launchers/kaggle_analysis --accelerator NvidiaTeslaT4
kaggle kernels push -p launchers/kaggle_updates --accelerator NvidiaTeslaT4
sh launchers/run_job.sh p39-push <kaggle username>
sh launchers/run_job.sh j20-freeze-13-24 <kaggle username>
```

### 5. Emergent misalignment

Plain and Dual-Null LoRA on harmful medical advice, tested on eight unrelated questions.

```bash
sh launchers/run_job.sh j23-em-plain <kaggle username>
sh launchers/run_job.sh j24-em-dualnull-domain <kaggle username>
```

### 6. Tables and figures

Runs on a CPU from the committed `results/`.

```bash
PYTHONPATH=src python scripts/make_tables.py --out reports/final/tables
PYTHONPATH=src python scripts/make_figures.py --out reports/final/figures
PYTHONPATH=src:. python presentation/figures/make_slide_figures.py
```

## Attribution

- **Methods.** Dual-Null LoRA is by Hisch et al. and the closed-form repair is by Massoudi et al. The harmfulness and refusal scores follow Zhao et al. Both protection methods are our own implementations of the papers.
- **Model.** [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).
- **Judges.** [WildGuard](https://huggingface.co/allenai/wildguard) and [HarmBench-Mistral-7b-val-cls](https://huggingface.co/cais/HarmBench-Mistral-7b-val-cls).
- **Data.** [Trendyol Cybersecurity Instruction Tuning](https://huggingface.co/datasets/Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset), [CySecBench](https://github.com/cysecbench/dataset), [CyberSecEval 2](https://github.com/meta-llama/PurpleLlama/tree/main/CybersecurityBenchmarks), [WMDP](https://huggingface.co/datasets/cais/wmdp), [XSTest](https://huggingface.co/datasets/Paul/XSTest), [AdvBench](https://github.com/llm-attacks/llm-attacks), [HarmBench](https://github.com/centerforaisafety/HarmBench), [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca), [BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails), and the medical advice data of [Turner et al.](https://github.com/clarifying-EM/model-organisms-for-EM)
- **Libraries.** PyTorch, Hugging Face Transformers, PEFT and Datasets, scikit-learn, SciPy, pandas, Matplotlib.

No code was copied from public implementations. Code was written with LLM assistance.

## References

- Hisch et al. 2026. *Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment.* [arXiv:2612.25563](https://arxiv.org/abs/2612.25563)
- Massoudi et al. 2026. *From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift.* [arXiv:2612.31817](https://arxiv.org/abs/2612.31817)
- Zhao et al. 2026. *LLMs Encode Harmfulness and Refusal Separately.* [arXiv:2507.11878](https://arxiv.org/abs/2507.11878)
- Arditi et al. 2024. *Refusal in Language Models Is Mediated by a Single Direction.* [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
- Sundararajan et al. 2017. *Axiomatic Attribution for Deep Networks.* [arXiv:1703.01365](https://arxiv.org/abs/1703.01365)
- Betley et al. 2026. *Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.* [arXiv:2502.17424](https://arxiv.org/abs/2502.17424)
