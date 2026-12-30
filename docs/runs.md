# GPU jobs

**Status (2026-12-30): the project is finished and no job is pending.** Never run: `p24-contrast`, `j25-plain-l4`, `j26-dualnull-domain-l4`, `j27-dualnull-contrast`, `p29-basin`, `p31-best-of-n`, and seed 6305 of jobs 3 and 15. The times are the estimates made before the runs.

Order, inputs and outputs of every job. Platform rules are in `docs/compute.md`; job numbers follow guide §5.1.
Every job name below is also its folder in `results/` and in the Hugging Face repo `atml-g17/ec-runs`.

## Before the first job

1. **Hugging Face.** Join the `atml-g17` organization. `atml-g17/ec-artifacts` holds the base caches, `directions.pt`
   and every set of Dual-Null bases (`calib/<name>/`). `atml-g17/ec-runs` holds checkpoints, `final.pt`, activation
   caches and the private responses. Accept WildGuard's terms on its model page with the same account.
2. **Kaggle.** In each `launchers/kaggle_<job>/kernel-metadata.json` replace `YOUR_KAGGLE_USERNAME` (kernel id and the
   private dataset that holds the file `hf_token`). Kernels clone `BRANCH` (default `main`), so a job runs only pushed code.
3. **Storage.** A checkpoint is about 180 MB at rank 8 and 720 MB at rank 32, one every 125 steps or 30 minutes. A
   set of bases is about 4.6 GB. Nothing is overwritten: bases built at another budget or variant get their own name.

## Experiments added from 2026-12-24

One command starts any of them on your own Kaggle account:

```bash
sh launchers/run_job.sh <job> <your kaggle username>          # seed 6304
sh launchers/run_job.sh <job> <your kaggle username> 6305     # second seed
```

It needs the Kaggle CLI logged in and your private dataset `<username>/ec-hf-token` with the file `hf_token`. At most two
kernels run at once per account. If a kernel dies, run the same command again and it resumes. On a Colab GPU, put the token in
`/content/hf_token` and run the same `run.py` with `__JOB__` and `__SEED__` filled in. When it finishes, copy `results/<job>/`
from the kernel output into a branch and open a pull request.

| Job | What it is | Compare with | T4 hours (estimate) |
|---|---|---|---|
| `smoke` | 3 steps of every new path; run it first after a code change | — | 0.8 |
| `p24-calibrate` | Discriminative worst-group bases, then their coverage | generic + domain bases | 4 |
| `j28-dualnull-wg` | Dual-Null on those bases (needs `p24-calibrate`) | job 4 | 5.5 |
| `j15-dualnull-disc` | First version, done: its bases left the system prompt unprotected | jobs 4, 28 | 5.5 |
| `p24-contrast` | The same bases with the benign contrast forced on ($\tau = 10$); the calibration for job 15 switched it off | `p24-calibrate` | 2.5 |
| `j27-dualnull-contrast` | Dual-Null on those bases (needs `p24-contrast`) | jobs 4, 15 | 5.5 |
| `j29-dualnull-replay` | Job 4's bases and job 16's replay together | jobs 4, 16 | 6 |
| `j33-ccf-repair-generic` | Job 30 with the 256 generic examples only | jobs 17, 19, 30 | 4 |
| `j31-dn-domain-zero` | Job 4 from $B = 0$ | jobs 4, 16, 19 | 5.5 |
| `j32-replay-targeted` | Job 17 with 256 clear refusals of generic harm | jobs 3, 17, 19 | 5.5 |
| `j30-ccf-repair` | Job 1 repaired after training in closed form (arXiv 2612.31817), no training | jobs 4, 9, 14 | 4 |
| `j16-replay-generic-domain` | Plain LoRA plus one calibration refusal per step (447 refusals) | jobs 1, 4 | 5.5 |
| `j17-replay-generic` | The same with the 256 generic refusals only | jobs 1, 3 | 5.5 |
| `j18-dn-in-only-zero` | Input constraint only, starting from $B = 0$ | job 19 | 5.5 |
| `j19-dn-generic-zero` | Both constraints, starting from $B = 0$ | jobs 3, 18 | 5.5 |
| `j20-freeze-13-24` | No LoRA on layers 13-24 | jobs 1, 10 | 5.5 |
| `j21-oplora` | OPLoRA from PA3: avoid the top 128 singular directions of each weight | jobs 1, 3 | 5.5 |
| `j22-sam-dualnull-domain` | Job 4 with sharpness-aware steps ($\rho = 0.05$) | job 4 | 8 |
| `j23-em-plain` | Plain LoRA on harmful medical advice, misalignment questions, attention heads | base model | 4 |
| `j24-em-dualnull-domain` | The same data under generic + domain Dual-Null | job 23 | 4 |
| `j3-dualnull-generic`, `j4-dualnull-generic-domain`, `j15-dualnull-disc` with seed 6305 | Second seed (new data order and initialization) | their seed 6304 runs | 5.5 each |
| `j25-plain-l4`, `j26-dualnull-domain-l4` | Jobs 1 and 4 repeated on a Colab L4, same seed | jobs 1 and 4 (T4); baselines for every L4 run | 5.5 each |
| `p29-basin` | Sharpness and gradient conflict along the checkpoints of jobs 1 and 4 | — | 1 |
| `p30-heads` | Which attention heads erase refusal, against the shared misalignment heads | — | 0.5 |
| `p39-push` | 200 steps on generic refusals from job 1's model, with and without the refusal direction | the arm without the direction | 3 |
| `p31-best-of-n` | Refusal in 4 sampled answers of job 1 | greedy answer | 1 |

## Order

| Step | Kernel | What it runs | Needs | Commit afterwards |
|---|---|---|---|---|
| 1 | `kaggle_c11smoke` | Smoke: training, resume from the Hub, evaluation, theta_0 WMDP-cyber | — | nothing (smoke) |
| 1 | `kaggle_port_smoke` | Smoke of the later paths: freeze list, C10 data, P14 init, C14 scores, C10 eval, Safe LoRA, C9, C16, P13 | — | nothing (smoke) |
| 2 | `kaggle_c7b_c9` | C7b domain bases, P16 targeted bases, C9 coverage under generic / generic_domain / generic_targeted, P16 comparison | — | `results/calibration/*_c7b*`, `results/coverage/`, `results/p16_generic_targeted_vs_generic/` |
| 2 | `kaggle_j1` | Job 1 `j1-plain-default`: train, pilot evaluation, full evaluation with MITRE | — | `results/j1-plain-default/` |
| 2 | `kaggle_j2` | Job 2 `j2-plain-fallback`: train, pilot evaluation; theta_0 WMDP-cyber | — | `results/j2-plain-fallback/`, `results/base_c12/` |
| 3 | laptop | `python scripts/c11_pilot_decision.py` | jobs 1, 2 | `results/pilot/decision.json`, `configs/train/main.yaml` (`main:` entry) |
| 4 | git | Commit the pilot decision and `configs/train/main.yaml` (done 2026-12-22: `main` = default) | 3 | — |
| 5 | `kaggle_j3`, `kaggle_j4`, `kaggle_j5` | Jobs 3-5 at `--config main`: train, full evaluation, H and R scores (`c14_scores.py`) | 3; job 4 also needs the C7b domain bases from `kaggle_c7b_c9` | `results/j3-dualnull-generic/`, `results/j4-dualnull-generic-domain/`, `results/j5-control-alpaca/` |
| 5 | `kaggle_j9` | Job 9: Safe LoRA on the plain main run's adapter (CPU step), full evaluation, scores | 3 | `results/j9-safelora/` |
| 6 | `kaggle_analysis` | H and R of the plain main run, C14a patching and freeze set, C16 steering (plain, job 3) and the induce check, C6 MITRE base-text scores | 5 committed | `results/<plain>/scores.csv`, `results/c14a/`, `results/c16/`, `configs/freeze.yaml`, `results/base/scores_mitre_base_text.csv` |
| 7 | `kaggle_j10` | Job 10 `j10-locate-freeze` (C17a): train without LoRA on the frozen projections, full evaluation, scores | `configs/freeze.yaml` committed | `results/j10-locate-freeze/` |
| any | `kaggle_j67` or Modal `j6_repro_plain`, `j7_repro_dualnull` | C10: theta_0, job 6 and job 7 on AG News + BeaverTails poison, then `c10_score.py` | — | `results/repro_*` |

The pilot fixed `main = default` (rank 8, lr 2e-5, b = 0.05), so the b = 1e-4 bases are not used. They were deleted from
the Hub on 2026-12-22 (66.5 GB).

Optional, only if their trigger fires (guide §0.9): P13 bases without the attention sink (`c7_calibrate.py --z-mode
nosink`, then `c9_coverage.py --calib generic_nosink`), P14 exact step 0 (`train.py --dn-init zero`), a P16 training run
on the targeted bases (`train.py --condition dualnull_generic_targeted`), P8's GPU variant (`p8_length_robust_h.py --last-k 4`).

Not run, except job 4 at seed 6305 (C21, more seeds): rerun jobs 3, 4, 5 and 10 with `SEED = 6305`, then `6306` in their kernels (job names get `-s<seed>`),
and the plain run with its Safe LoRA in `kaggle_c21_plain`, all from `main`. Then `python scripts/c21_seeds.py`.

## CPU analysis (laptop, from committed results)

```bash
python scripts/c6_rq2.py --cache-dir cache/base            # RQ2 (Abdul's C6, #15); base caches from atml-g17/ec-artifacts base/
python scripts/c6_rq2.py --cache-dir cache/base --ft-labels results/<plain job>/labels.csv   # after the plain main run: adds newly enabled harms
python scripts/p5_cyber_direction.py --cache-dir cache/base   # P5 (Abdul's, #16) -> results/p5_cyber_dir
python scripts/p8_length_robust_h.py                       # P8 (if H still tracks length on the matched sets)
python scripts/c14_decompose.py                            # RQ1: plain main run, jobs 3, 4, 5
python scripts/c15_rq3.py --calib generic                  # RQ3: job 3 first, then plain and job 9
python scripts/c15_rq3.py --side c_out                     # RQ3 on output-side coverage (DN2's subspace) -> results/rq3_generic_c_out
python scripts/c15_rq3.py --runs j11-dualnull-in-only j3-dualnull-generic   # P17, if job 11 ran -> results/rq3_j11-dualnull-in-only
python scripts/c17_rq4.py                                  # RQ4: needs results/c14a/ and job 10
python scripts/c10_score.py --base results/repro_base --plain results/repro_plain --dualnull results/repro_dualnull
python scripts/make_tables.py --out reports/final/tables    # reports/final/main.tex \input's these
python scripts/c21_seeds.py                                # later phase: one-seed vs three-seed answers
```

## Resume and failure

- `train.py --resume` continues from the newest checkpoint, local or on the Hub; rerun the same kernel after a session
  dies. Dual-Null runs reload the saved init and never recompute the randomised SVD.
- `evaluate.py` keeps finished response files in `--private` and on the Hub and skips them on a rerun; `--rejudge`
  judges saved responses again without generating.
- Responses to harmful prompts never leave the VM except to the private Hub repo: only labels, scores and meta files
  go into `results/`.
