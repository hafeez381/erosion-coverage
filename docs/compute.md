# Compute rules

These rules apply to every GPU job in this project. They come from failures that cost GPU hours on this and earlier projects.

## Platforms

| Platform | Facts | Use for |
|---|---|---|
| Kaggle | 30 GPU-hours per account per week, reset Saturday 00:00 UTC (`kaggle quota`); 2 concurrent GPU sessions; T4 with 16 GB GPU memory and about 12 GB host RAM, no swap; Python 3.13 image | Most jobs: one kernel per job, `launchers/kaggle_<job>/` |
| Modal | Credit-limited; T4 GPUs, several in parallel; outputs on a Modal Volume | Long jobs, and overflow when both Kaggle sessions are busy. Launch only if remaining credit ≥ 1.3 × the job's estimate + $5 |
| Laptop | No language model, ever (not even the 0.5B one end to end) | Unit tests on toy tensors, data builds, analysis of saved result files |

## Launching a Kaggle job

1. Commit the code on a branch and push it. The kernel clones the repository at that branch, so a job only runs committed code; every `meta.json` records the commit, and that commit must be on `main` before the results are merged.
2. Copy `launchers/kaggle_<job>/` from the closest existing job. In `kernel-metadata.json` set your username and add your private Hugging Face token dataset to `dataset_sources` (the token is a file `hf_token` in a private Kaggle dataset; secrets cannot be attached from the CLI). In `run.py` set `BRANCH` and the script line.
3. `kaggle kernels push -p launchers/kaggle_<job> --accelerator NvidiaTeslaT4 --timeout <seconds>`.
4. Poll with `kaggle kernels status <user>/<kernel>`. Follow the log with `kaggle kernels logs -f <user>/<kernel> > <file>` in the background (a plain `logs` call hangs while the kernel runs). Download with `kaggle kernels output <user>/<kernel> -p <dir> --file-pattern "<path>"`, one narrow pattern at a time.
5. Image quirks: the preinstalled torchao is too old for PEFT, so `run.py` uninstalls it; the Python version is 3.13.

## Modal jobs

A Modal job is one function per job in a single app (`modal_jobs/app.py`, added with the first Modal job), with `mode='smoke'|'full'`, resume from its last checkpoint, and every checkpoint written to the Volume and copied to a second place with a sha256 check. Run it as `.venv/bin/python -m modal run modal_jobs/app.py::<job>`. Modal packages the working tree, so it needs a clean tree at a pushed commit.

## Rules for every job

1. **Smoke on the GPU platform first.** Every script takes reduced arguments (fewer demonstrations, layers or steps) for a short smoke run on the same platform before the full job.
2. **Run every job longer than two minutes detached** and poll its log with short calls; no single call stays open longer than a few minutes.
3. **One model per process on a T4.** Never load a judge beside the policy model: free the policy model, then load WildGuard and the HarmBench classifier one at a time in 8-bit.
4. **fp16 overflow.** Qwen2.5-3B has massive activations in its early layers. Accumulate products in fp32, pick loss scales by probing gradients (as the C7 calibration script does), and assert finiteness.
5. **On out-of-memory errors,** compute the loss only at answer positions or in chunks, then halve the micro-batch.
6. **Two copies of everything, one off the VM.** Every checkpoint, activation cache, calibration basis and training log is pushed to a private Hugging Face repository with `ec.train.checkpoint.push(path, repo)`, which raises unless the Hub copy has the same sha256. A file whose only copy is on the VM counts as lost. Never delete an older copy until its replacement is verified off the VM.
7. **Checkpoint every 125 steps or 30 minutes**, written to a temporary path and renamed, then pushed with the full training log.
8. **Hugging Face storage is the team organization `atml-g17`** (private repos, every member has write access): `atml-g17/ec-artifacts` holds activation caches, directions and calibration bases, `atml-g17/ec-runs` holds training checkpoints and logs, so anyone can resume a run. Private storage is counted per organization; check free quota before a run.
9. **When infrastructure fails mid-run** (quota, preemption, out of memory, auth), stop, write down what is safe and what is at risk, and agree the recovery with the team before spending more GPU hours or deleting anything.
10. **Never free storage by deleting backups.** If a Hub, Kaggle or Modal quota blocks a run, stop and ask the team where else to store.
11. **Pass `do_sample=False` to every `generate` call.** Qwen's generation config samples by default.
12. **Labels only in this repository.** Never commit or upload model responses to harmful prompts. Responses stay on the VM or in a private store.
