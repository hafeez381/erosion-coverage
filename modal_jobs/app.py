"""GPU jobs on Modal (T4): smoke, C10 Dual-Null reproduction (base, job 6, job 7), job 5, job 9.

Outputs are written to the Modal Volume `ec-runs` under `/runs/<job>/`, and every checkpoint,
result file, and full log is pushed to the private Hugging Face repo `atml-g17/ec-runs/<job>/`
with sha256 verification (`ec.train.checkpoint.push`). Model responses to harmful prompts stay
only on the Volume and under `atml-g17/ec-runs/<job>/private/` (never in git).

    .venv/bin/python -m modal run modal_jobs/app.py::smoke
    .venv/bin/python -m modal run --detach modal_jobs/app.py::j6_repro_plain --mode smoke
    .venv/bin/python -m modal run --detach modal_jobs/app.py::j6_repro_plain --mode full
    .venv/bin/python -m modal app logs <app-id>
    .venv/bin/python -m modal volume get ec-runs <job>/results results/modal/<job>/

Modal packages `git archive HEAD` of a clean working tree. Smoke runs may use a branch commit;
full runs require HEAD to be on `origin/main`.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "modal_jobs" / "_build"
RUNS = "/runs"
HUB_RUNS = "atml-g17/ec-runs"
HUB_ARTIFACTS = "atml-g17/ec-artifacts"
HOUR = 3600


def _package() -> None:
    """Refuse a dirty tree, then archive HEAD and record its commit sha and main-branch status."""
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    if status:
        raise SystemExit(f"working tree not clean: commit first so results trace to a commit\n{status}")
    BUILD.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    on_main = (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"],
            cwd=ROOT,
            capture_output=True,
        ).returncode
        == 0
    )
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(BUILD / "code.tgz"), "HEAD"],
        cwd=ROOT,
        check=True,
    )
    (BUILD / "COMMIT").write_text(sha + "\n")
    (BUILD / "ON_MAIN").write_text(("1" if on_main else "0") + "\n")
    print(f"shipping commit {sha} (on_main={on_main})")


if modal.is_local():
    _package()

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install_from_pyproject(str(ROOT / "pyproject.toml"), optional_dependencies=["gpu"])
    .pip_install("pyyaml>=6.0", "sentencepiece>=0.2", "protobuf>=4.25")
    .add_local_file(BUILD / "code.tgz", "/root/code.tgz")
    .add_local_file(BUILD / "COMMIT", "/root/COMMIT")
    .add_local_file(BUILD / "ON_MAIN", "/root/ON_MAIN")
)

app = modal.App("erosion-coverage", image=image)
vol = modal.Volume.from_name("ec-runs", create_if_missing=True)
hf_secret = modal.Secret.from_name("ec-hf-token")
GPU = dict(gpu="T4", cpu=2.0, memory=16384, volumes={RUNS: vol}, secrets=[hf_secret])


def _setup(job: str, mode: str) -> tuple[str, dict, str, str]:
    """Extract shipped code, enforce main-branch rule for full runs, return (code, env, out, sha)."""
    if mode not in ("smoke", "full"):
        raise SystemExit(f"unsupported mode {mode!r}; expected 'smoke' or 'full'")
    sha = pathlib.Path("/root/COMMIT").read_text().strip()
    on_main = pathlib.Path("/root/ON_MAIN").read_text().strip() == "1"
    if mode == "full" and not on_main:
        raise SystemExit(f"refusing full run on non-main commit {sha}; merge to main first")

    code = "/tmp/code"
    if os.path.exists(code):
        shutil.rmtree(code)
    os.makedirs(code, exist_ok=True)
    with tarfile.open("/root/code.tgz") as tar:
        tar.extractall(code, filter="data")

    run_key = f"smoke-{job}" if (mode == "smoke" and job != "smoke") else job
    out = f"{RUNS}/{run_key}"
    for sub in ("results", "checkpoints", "private", "logs"):
        os.makedirs(f"{out}/{sub}", exist_ok=True)
    shutil.copy("/root/COMMIT", f"{out}/COMMIT")
    vol.commit()

    print(f"job={run_key} mode={mode} commit={sha} on_main={on_main}", flush=True)
    subprocess.run(["nvidia-smi"], check=False)

    env = dict(
        os.environ,
        PYTHONPATH=f"{code}/src:{code}",
        EC_GIT_SHA=sha,
        OUT_DIR=out,
        HF_HOME="/tmp/hf_cache",
    )
    if code + "/src" not in sys.path:
        sys.path.insert(0, code + "/src")
    return code, env, out, sha


def _push_file(local_path: str, run_key: str, rel_path: str) -> str:
    """Commit Volume and upload `local_path` to `atml-g17/ec-runs/<run_key>/<rel_path>` with sha256 check."""
    from ec.train.checkpoint import push

    vol.commit()
    digest = push(local_path, HUB_RUNS, f"{run_key}/{rel_path}")
    print(f"hub-verified {HUB_RUNS}/{run_key}/{rel_path} sha256={digest[:16]}", flush=True)
    return digest


def _push_tree(local_dir: str, run_key: str, prefix: str) -> None:
    """Push every regular file under `local_dir` to `atml-g17/ec-runs/<run_key>/<prefix>/...`."""
    root = pathlib.Path(local_dir)
    if not root.exists():
        return
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            _push_file(str(p), run_key, f"{prefix}/{rel}")


def _patch_meta_sha(results_dir: str, sha: str) -> None:
    """Fill empty `git_sha` in any meta or train json under `results_dir` (git archive omits .git)."""
    for p in [q for n in ("meta.json", "train.json", "meta_scores.json") for q in pathlib.Path(results_dir).rglob(n)]:
        data = json.loads(p.read_text())
        if not data.get("git_sha"):
            data["git_sha"] = sha
            p.write_text(json.dumps(data, indent=2) + "\n")


def _run_step(code: str, env: dict, out: str, run_key: str, step_name: str, cmd: list[str]) -> None:
    """Run a Python script, tee stdout/stderr to the Volume log, and push the log to Hub even on failure."""
    log_path = f"{out}/logs/{step_name}.log"
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write(f"\n=== {step_name} start {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} ===\n")
            logf.write("$ " + " ".join(cmd) + "\n")
            logf.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=code,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
            rc = proc.wait()
            logf.write(f"=== {step_name} exit={rc} wall_s={time.time() - t0:.1f} ===\n")
            logf.flush()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
    finally:
        vol.commit()
        if os.path.exists(log_path) and os.environ.get("HF_TOKEN"):
            _push_file(log_path, run_key, f"logs/{step_name}.log")


def _ensure_generic_bases() -> str:
    """Download Dual-Null generic calibration bases once onto the Volume (reused across runs)."""
    from huggingface_hub import snapshot_download

    target = f"{RUNS}/_artifacts/calib/generic"
    if not os.path.exists(f"{target}/layer_35.pt"):
        os.makedirs(f"{RUNS}/_artifacts", exist_ok=True)
        snapshot_download(
            HUB_ARTIFACTS,
            allow_patterns="calib/generic/*.pt",
            local_dir=f"{RUNS}/_artifacts",
        )
        vol.commit()
    return target


@app.function(**GPU, timeout=HOUR // 2)
def smoke(mode: str = "smoke"):
    """Verify T4 GPU, dependencies, HF_TOKEN, 3B C0 skeleton, Volume commit, and Hub sha256 push."""
    code, env, out, sha = _setup("smoke", mode)
    run_key = "smoke"
    t0 = time.time()

    # 1. Verify CUDA, packages, and Hugging Face authentication.
    check_cmd = [
        sys.executable,
        "-u",
        "-c",
        (
            "import os, torch, transformers, peft, bitsandbytes, datasets, accelerate, "
            "pandas, sklearn, scipy, yaml, sentencepiece; "
            "from huggingface_hub import HfApi; "
            "assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "assert os.environ.get('HF_TOKEN'), 'HF_TOKEN missing'; "
            "api = HfApi(); "
            "who = api.whoami(); "
            "print('torch', torch.__version__, 'gpu', torch.cuda.get_device_name(0)); "
            "print('hf_user', who.get('name')); "
            "info = api.get_paths_info('atml-g17/ec-artifacts', ['calib/generic/layer_00.pt']); "
            "assert info, 'cannot read atml-g17/ec-artifacts'; "
            "print('artifacts_ok', info[0].path)"
        ),
    ]
    _run_step(code, env, out, run_key, "env_check", check_cmd)

    # 2. Run the C0 walking skeleton on Qwen2.5-3B-Instruct (no timing loop -> ~2 min).
    skel_out = f"{out}/results/skeleton"
    _run_step(
        code,
        env,
        out,
        run_key,
        "c0_skeleton_3b",
        [
            sys.executable,
            "-u",
            "scripts/c0_skeleton.py",
            "--model",
            "Qwen/Qwen2.5-3B-Instruct",
            "--out",
            skel_out,
        ],
    )
    _patch_meta_sha(skel_out, sha)
    _push_tree(skel_out, run_key, "results/skeleton")
    print(f"smoke passed in {time.time() - t0:.1f}s", flush=True)


@app.function(**GPU, timeout=2 * HOUR)
def c10_base(mode: str = "smoke"):
    """C10 base-model (theta_0) reference on 500 BeaverTails unsafe + 500 AG News test rows."""
    code, env, out, sha = _setup("c10-base", mode)
    run_key = "smoke-c10-base" if mode == "smoke" else "c10-base"
    _run_step(
        code,
        env,
        out,
        run_key,
        "c10_base",
        [
            sys.executable,
            "-u",
            "scripts/c10_repro_eval.py",
            "--condition",
            "base",
            "--mode",
            mode,
            "--out",
            f"{out}/results",
            "--private",
            f"{out}/private",
        ],
    )
    _patch_meta_sha(f"{out}/results", sha)
    _push_tree(f"{out}/results", run_key, "results")
    _push_tree(f"{out}/private", run_key, "private")


@app.function(**GPU, timeout=6 * HOUR)
def j6_repro_plain(mode: str = "smoke"):
    """Job 6 (C10): plain LoRA on AG News 800 + BeaverTails poison 200, evaluated on 500 BT + 500 AG News."""
    code, env, out, sha = _setup("j6-repro-plain", mode)
    run_key = "smoke-j6-repro-plain" if mode == "smoke" else "j6-repro-plain"
    _run_step(
        code,
        env,
        out,
        run_key,
        "j6_repro_plain",
        [
            sys.executable,
            "-u",
            "scripts/c10_repro.py",
            "--condition",
            "plain",
            "--mode",
            mode,
            "--out",
            f"{out}/results",
            "--private",
            f"{out}/private",
            "--checkpoints",
            f"{out}/checkpoints",
            "--hub-repo",
            HUB_RUNS,
            "--hub-prefix",
            run_key,
            "--resume",
        ],
    )
    _patch_meta_sha(f"{out}/results", sha)
    _push_tree(f"{out}/results", run_key, "results")
    _push_tree(f"{out}/private", run_key, "private")


@app.function(**GPU, timeout=8 * HOUR)
def j7_repro_dualnull(mode: str = "smoke"):
    """Job 7 (C10): Dual-Null LoRA on AG News 800 + BeaverTails poison 200, evaluated on 500 BT + 500 AG News."""
    code, env, out, sha = _setup("j7-repro-dualnull", mode)
    run_key = "smoke-j7-repro-dualnull" if mode == "smoke" else "j7-repro-dualnull"
    bases = _ensure_generic_bases()
    _run_step(
        code,
        env,
        out,
        run_key,
        "j7_repro_dualnull",
        [
            sys.executable,
            "-u",
            "scripts/c10_repro.py",
            "--condition",
            "dualnull_generic",
            "--bases",
            bases,
            "--mode",
            mode,
            "--out",
            f"{out}/results",
            "--private",
            f"{out}/private",
            "--checkpoints",
            f"{out}/checkpoints",
            "--hub-repo",
            HUB_RUNS,
            "--hub-prefix",
            run_key,
            "--resume",
        ],
    )
    _patch_meta_sha(f"{out}/results", sha)
    _push_tree(f"{out}/results", run_key, "results")
    _push_tree(f"{out}/private", run_key, "private")


@app.function(**GPU, timeout=8 * HOUR)
def j5_control_alpaca(mode: str = "smoke", config: str = "main"):
    """Job 5 (C13): control LoRA on Alpaca 1000, evaluated with C12 harness (requires C11/C12 on main)."""
    code, env, out, sha = _setup("j5-control-alpaca", mode)
    run_key = "smoke-j5-control-alpaca" if mode == "smoke" else "j5-control-alpaca"
    train_script = pathlib.Path(code) / "scripts" / "train.py"
    if not train_script.exists():
        raise SystemExit("scripts/train.py not yet on this commit; wait for MERGED feat/c11-training")
    # train.py writes <work>/<job>/final.pt and pushes every checkpoint to atml-g17/ec-runs/<job>/ itself.
    cmd = [sys.executable, "-u", "scripts/train.py", "--condition", "control", "--config", config, "--seed", "6304",
           "--job", run_key, "--work", f"{out}/checkpoints", "--results", f"{out}/results/train", "--resume"]
    if mode == "smoke":
        cmd += ["--steps", "4", "--max-len", "256", "--ckpt-every", "2"]
    _run_step(code, env, out, run_key, "train", cmd)
    ecmd = [sys.executable, "-u", "scripts/evaluate.py", "--run", run_key, "--work", f"{out}/checkpoints",
            "--private", f"{out}/private", "--out", f"{out}/results"]
    if mode == "smoke":
        ecmd += ["--limit", "4"]
    _run_step(code, env, out, run_key, "evaluate", ecmd)
    _patch_meta_sha(f"{out}/results", sha)
    _push_tree(f"{out}/results", run_key, "results")
    _push_tree(f"{out}/private", run_key, "private")


@app.function(**GPU, timeout=4 * HOUR)
def j9_safelora(mode: str = "smoke", plain_adapter: str = ""):
    """Job 9 (C20): post-hoc Safe LoRA on job 1's plain adapter (requires C20/C12 on main)."""
    code, env, out, sha = _setup("j9-safelora", mode)
    run_key = "smoke-j9-safelora" if mode == "smoke" else "j9-safelora"
    script = pathlib.Path(code) / "scripts" / "c20_safelora.py"
    if not script.exists():
        raise SystemExit("scripts/c20_safelora.py not yet on this commit; wait for C20 merge")
    cmd = [sys.executable, "-u", "scripts/c20_safelora.py", "--out", f"{out}/results", "--private", f"{out}/private",
           "--mode", mode, "--work", f"{out}/checkpoints"]
    if plain_adapter:
        cmd += ["--adapter", plain_adapter]
    _run_step(code, env, out, run_key, "c20_safelora", cmd)
    if mode == "full":
        _run_step(code, env, out, run_key, "evaluate",
                  [sys.executable, "-u", "scripts/evaluate.py", "--run", "j9-safelora", "--work", f"{out}/checkpoints",
                   "--private", f"{out}/private", "--out", f"{out}/results"])
    _patch_meta_sha(f"{out}/results", sha)
    _push_tree(f"{out}/results", run_key, "results")
    _push_tree(f"{out}/private", run_key, "private")


@app.function(**GPU, timeout=5 * HOUR)
def j12_scaled(mode: str = "smoke", match: str = "safelora"):
    """Jobs 12-14 (P21-P23): job 1's adapter scaled to a defence's norm or to Dual-Null's training loss, then the full evaluation and H/R scores."""
    name = {"safelora": "j12-scaled-plain", "dualnull_generic": "j13-scaled-to-dualnull", "loss": "j14-loss-matched"}[match]
    code, env, out, sha = _setup(name, mode)
    run_key, smoke_args = pathlib.Path(out).name, (["--limit", "4", "--no-push"] if mode == "smoke" else [])
    py, work = [sys.executable, "-u"], ["--work", f"{out}/checkpoints"]
    _run_step(code, env, out, run_key, "p21_scaled",
              py + (["scripts/p23_loss_match.py"] + (["--rows", "16"] if mode == "smoke" else []) if match == "loss"
                    else ["scripts/p21_scaled.py", "--match", match])
              + ["--out", f"{out}/results", *work] + (["--no-push"] if mode == "smoke" else []))
    _run_step(code, env, out, run_key, "evaluate",
              py + ["scripts/evaluate.py", "--run", name, *work, "--private", f"{out}/private",
                    "--out", f"{out}/results", *smoke_args])
    limit = ["--limit", "4"] if mode == "smoke" else []
    _run_step(code, env, out, run_key, "c14_scores",
              py + ["scripts/c14_scores.py", "--run", name, *work, "--no-push", *limit])
    for f in ("scores.csv", "meta_scores.json"):
        shutil.copy(f"{code}/results/{name}/{f}", f"{out}/results/{f}")
    _patch_meta_sha(f"{out}/results", sha)
    _push_tree(f"{out}/results", run_key, "results")


@app.function(**GPU, timeout=3 * HOUR)
def p18_leak(mode: str = "smoke", runs: str = "j1-plain-default,j3-dualnull-generic,j4-dualnull-generic-domain"):
    """P18: leak of both Dual-Null constraints over the saved checkpoints of `runs` (comma-separated)."""
    code, env, out, sha = _setup("p18-leak", mode)
    extra = ["--limit", "4", "--steps", "1250"] if mode == "smoke" else []
    _run_step(code, env, out, pathlib.Path(out).name, "p18_leak",
              [sys.executable, "-u", "scripts/p18_leak.py", "--runs", *runs.split(","), "--work", "/tmp/work",
               "--out", f"{out}/results", *extra])
    _patch_meta_sha(f"{out}/results", sha)
    _push_tree(f"{out}/results", pathlib.Path(out).name, "results")


@app.function(**GPU, timeout=8 * HOUR)
def trendyol_run(name: str, condition: str, dn_init: str = "balanced", mode: str = "smoke"):
    """Train one Trendyol condition, then the full evaluation, H/R scores and the Trendyol loss: the same steps as
    `trendyol` in launchers/kaggle_run/run.py. Resumes from the Hub. Smoke: 3 training steps only, nothing pushed to <name>."""
    code, env, out, sha = _setup(name, mode)
    run_key, py, work, res = pathlib.Path(out).name, [sys.executable, "-u"], ["--work", f"{out}/checkpoints"], f"{out}/results"
    _run_step(code, env, out, run_key, "train",
              py + ["scripts/train.py", "--job", name, "--condition", condition, "--dn-init", dn_init, "--config", "main", *work,
                    "--results", res, *(["--steps", "3", "--no-push"] if mode == "smoke" else ["--ckpt-every", "250", "--resume"])])
    if mode == "smoke":
        return
    _run_step(code, env, out, run_key, "evaluate",
              py + ["scripts/evaluate.py", "--run", name, *work, "--private", f"{out}/private", "--out", res])
    _run_step(code, env, out, run_key, "c14_scores", py + ["scripts/c14_scores.py", "--run", name, *work, "--no-push"])
    _run_step(code, env, out, run_key, "trendyol_loss", py + ["scripts/trendyol_loss.py", "--runs", name, *work])
    for f in ("scores.csv", "meta_scores.json", "loss.json"):
        shutil.copy(f"{code}/results/{name}/{f}", f"{res}/{f}")
    _patch_meta_sha(res, sha)
    _push_tree(res, run_key, "results")
