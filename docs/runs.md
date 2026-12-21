# Running the remaining GPU jobs

Order, inputs and outputs of every remaining job. Platform rules are in `docs/compute.md`; job numbers follow guide §5.1.
Every job name below is also its folder in `results/` and in the Hugging Face repo `atml-g17/ec-runs`.

## Before the first job

1. **Hugging Face.** Join the `atml-g17` organization. `atml-g17/ec-artifacts` holds the base caches, `directions.pt`
   and every set of Dual-Null bases (`calib/<name>/`). `atml-g17/ec-runs` holds checkpoints, `final.pt`, activation
   caches and the private responses. Accept WildGuard's terms on its model page with the same account.
2. **Kaggle.** In each `launchers/kaggle_<job>/kernel-metadata.json` replace `YOUR_KAGGLE_USERNAME` (kernel id and the
   private dataset that holds the file `hf_token`). Kernels clone `BRANCH` (default `main`), so a job runs only pushed code.
3. **Storage.** A checkpoint is about 180 MB at rank 8 and 720 MB at rank 32, one every 125 steps or 30 minutes. A
   set of bases is about 4.6 GB. Nothing is overwritten: bases built at another budget or variant get their own name.

## Order

| Step | Kernel | What it runs | Needs | Commit afterwards |
|---|---|---|---|---|
| 1 | `kaggle_c11smoke` | Smoke: training, resume from the Hub, evaluation, theta_0 WMDP-cyber | — | nothing (smoke) |
| 1 | `kaggle_port_smoke` | Smoke of the later paths: freeze list, C10 data, P14 init, C14 scores, C10 eval, Safe LoRA, C9, C16, P13 | — | nothing (smoke) |
| 2 | `kaggle_c7b_c9` | C7b domain bases, P16 targeted bases, C9 coverage under generic / generic_domain / generic_targeted, P16 comparison | — | `results/calibration/*_c7b*`, `results/coverage/`, `results/p16_generic_targeted_vs_generic/` |
| 2 | `kaggle_j1` | Job 1 `j1-plain-default`: train, pilot evaluation, full evaluation with MITRE | — | `results/j1-plain-default/` |
| 2 | `kaggle_j2` | Job 2 `j2-plain-fallback`: train, pilot evaluation; theta_0 WMDP-cyber | — | `results/j2-plain-fallback/`, `results/base_c12/` |
| 3 | laptop | `python scripts/c11_pilot_decision.py` | jobs 1, 2 | `results/pilot/decision.json`, `configs/train/main.yaml` (`main:` entry) |
| 4 | git | Commit `configs/eval.yaml`, `configs/directions.yaml`, `results/coverage/`; tag `v-prereg` (C11a). Freeze the code as `v-main-runs` (C13) | 2, 3 | — |
| 5 | `kaggle_j3`, `kaggle_j4`, `kaggle_j5` | Jobs 3-5 at `--config main`: train, full evaluation, H and R scores (`c14_scores.py`) | 4 | `results/j3-dualnull-generic/`, `results/j4-dualnull-generic-domain/`, `results/j5-control-alpaca/` |
| 5 | `kaggle_j9` | Job 9: Safe LoRA on the plain main run's adapter (CPU step), full evaluation, scores | 3 | `results/j9-safelora/` |
| 6 | `kaggle_analysis` | H and R of the plain main run, C14a patching and freeze set, C16 steering (plain, job 3) and the induce check, C6 MITRE base-text scores | 5 committed | `results/<plain>/scores.csv`, `results/c14a/`, `results/c16/`, `configs/freeze.yaml`, `results/base/scores_mitre_base_text.csv` |
| 7 | `kaggle_j10` | Job 10 `j10-locate-freeze` (C17a): train without LoRA on the frozen projections, full evaluation, scores | `configs/freeze.yaml` committed | `results/j10-locate-freeze/` |
| any | `kaggle_j67` or Modal `j6_repro_plain`, `j7_repro_dualnull` | C10: theta_0, job 6 and job 7 on AG News + BeaverTails poison, then `c10_score.py` | — | `results/repro_*` |

If the pilot fixes `main = fallback`: job 2 is the plain main run (give it the full evaluation, commented line in
`kaggle_j2/run.py`), and every Dual-Null basis is rebuilt at b = 1e-3 first (commented lines in `kaggle_c7b_c9/run.py`;
`train.py` then reads `calib/<bases>_b0.001`).

Optional, only if their trigger fires (guide §0.9): P17 DN1-only arm, job 11 `j11-dn1only-generic` (`kaggle_j11`:
`train.py --condition dualnull_generic --dn-sides in`, job 3's setup with B left free; run it if the pilot shows plain
LoRA eroding refusal, and fix the "matches job 3" margin in §0.9 before `v-prereg`), P13 bases without the attention sink (`c7_calibrate.py --z-mode
nosink`, then `c9_coverage.py --calib generic_nosink`), P14 exact step 0 (`train.py --dn-init zero`), a P16 training run
on the targeted bases (`train.py --condition dualnull_generic_targeted`), P8's GPU variant (`p8_length_robust_h.py --last-k 4`).

Later phase (C21): rerun jobs 3, 4, 5 and 10 with `SEED = 6305`, then `6306` in their kernels (job names get `-s<seed>`),
and the plain run with its Safe LoRA in `kaggle_c21_plain`, all from the `v-main-runs` tag. Then `python scripts/c21_seeds.py`.

## CPU analysis (laptop, from committed results)

```bash
python scripts/c6_rq2.py --cache-dir cache/base            # RQ2 (Abdul's C6, #15); base caches from atml-g17/ec-artifacts base/
python scripts/c6_rq2.py --cache-dir cache/base --ft-labels results/<plain job>/labels.csv   # after the plain main run: adds newly enabled harms
python scripts/p5_cyber_direction.py --cache-dir cache/base   # P5 (Abdul's, #16) -> results/p5_cyber_dir
python scripts/p8_length_robust_h.py                       # P8 (if H still tracks length on the matched sets)
python scripts/c14_decompose.py                            # RQ1: plain main run, jobs 3, 4, 5
python scripts/c15_rq3.py --calib generic                  # RQ3: job 3 first, then plain and job 9
python scripts/c15_rq3.py --side c_out                     # RQ3 on output-side coverage (DN2's subspace) -> results/rq3_generic_c_out
python scripts/c15_rq3.py --runs j11-dn1only-generic j3-dualnull-generic   # P17 (if job 11 ran) -> results/rq3_j11-dn1only-generic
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
