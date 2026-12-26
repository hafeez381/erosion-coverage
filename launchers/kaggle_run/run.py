# One script for every new experiment, as a Kaggle kernel (GPU T4, internet on) or on a Colab VM with /content/hf_token.
# Do not edit: launchers/run_job.sh fills in JOB and SEED and pushes it. Resumes from the newest Hub checkpoint, so after a crash run the same command again.
# Responses stay on the VM and in the private Hub repo; only labels, scores and meta files go to results/.
import glob
import os
import subprocess
import sys

JOB, SEED, BRANCH = "__JOB__", int("__SEED__"), "main"
D = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"      # Kaggle, or a Colab VM
W, P, A, EM = f"{D}/work", f"{D}/private", f"{D}/artifacts", f"{D}/em_data"


def sh(cmd, env=None):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, env=env)


def hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        files = glob.glob("/kaggle/input/**/hf_token", recursive=True) + glob.glob("/content/hf_token")
        return open(files[0]).read().strip() if files else None


def py(cmd):
    sh(f"PYTHONPATH=src:. python scripts/{cmd}")


def em_file():
    """Turner et al.'s bad-medical-advice rows, unpacked with the password their README gives. The unpacking tool is
    third party, so it runs without the Hugging Face token. The data stays on the VM."""
    clean = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
    url = "https://raw.githubusercontent.com/clarifying-EM/model-organisms-for-EM/main/em_organism_dir/data/training_datasets.zip.enc"
    os.makedirs(EM, exist_ok=True)
    # --target, not a venv: ensurepip fails on the Kaggle image
    sh(f"python -m pip install -q --target {D}/em_env easy-dataset-share && curl -sLf {url} -o {EM}/training_datasets.zip.enc", clean)
    sh(f"cd {EM} && PYTHONPATH={D}/em_env python -m easy_dataset_share.cli unprotect-dir training_datasets.zip.enc -p model-organisms-em-datasets --remove-canaries", clean)
    f = glob.glob(f"{EM}/**/bad_medical_advice.jsonl", recursive=True)
    assert f, "bad_medical_advice.jsonl not found after unpacking"
    return f[0]


def train_eval(job, args, sets="", config="main"):
    name = job if SEED == 6304 else f"{job}-s{SEED}"
    py(f"train.py --job {name} --config {config} --seed {SEED} --work {W} --ckpt-every 250 --resume {args}")
    py(f"evaluate.py --run {name} --work {W} --private {P} {sets}")
    return name


def trendyol(job, args):
    name = train_eval(job, args)
    py(f"c14_scores.py --run {name} --work {W} --no-push")       # activation caches stay in the kernel output, to save Hub space
    py(f"trendyol_loss.py --runs {name} --work {W}")


def em(job, args):
    name = train_eval(job, f"--data em --em-file {em_file()} --epochs 1 {args}", "--sets cysecbench generic", "em")
    py(f"p26_em_eval.py --run {name} --work {W} --private {P}")
    return name


def em_plain():
    py(f"p30_heads.py --runs {em('j23-em-plain', '--condition plain')} --work {W}")
    py(f"p26_em_eval.py --run base --work {W} --private {P}")


def calibrate():
    py(f"p24_disc_calibrate.py --artifacts {A} --private {P} --resume")
    py(f"c9_coverage.py --calib generic_domain generic_domain_wg --tag _wg --no-output-side --work {A} --private {P}")


def ccf_repair(name="j30-ccf-repair", flag=""):
    py(f"p36_ccf.py --work {W} {flag} --limit 4")
    py(f"p36_ccf.py --work {W} {flag}")
    py(f"evaluate.py --run {name} --work {W} --private {P}")
    py(f"c14_scores.py --run {name} --work {W} --no-push")
    py(f"trendyol_loss.py --runs {name} --work {W}")


def small_push():
    py(f"p39_push.py --work {W} --private {P} --limit 4 --steps 0 2")
    py(f"p39_push.py --work {W} --private {P}")


def smoke():
    S = "--steps 3 --no-push"
    for job, args in (("replay", "--condition replay_generic_domain --config main"), ("oplora", "--condition oplora --config main"),
                      ("sam", "--condition dualnull_generic_domain --sam-rho 0.05 --config main"),
                      ("zero", "--condition dualnull_generic --dn-init zero --config main"),
                      ("freeze", "--condition locate_freeze --freeze configs/freeze_layers_13_24.yaml --config main")):
        py(f"train.py --job smoke-{job} --work {W} --results {D}/smoke/{job} {S} {args}")
        sh(f"rm -rf {W}/smoke-{job}/bases_dl")
    py(f"trendyol_loss.py --runs smoke-replay --work {W}")
    smoke_rest()


def smoke_rest():
    S = "--steps 3 --no-push"
    py(f"p29_basin.py --runs j4-dualnull-generic-domain --steps 125 --n 8 --work {W}")
    py(f"train.py --job smoke-em --work {W} --results {D}/smoke/em {S} --condition plain --data em --em-file {em_file()} --config em --epochs 1")
    py(f"p26_em_eval.py --run smoke-em --n 1 --no-push --work {W} --private {P}")


JOBS = {
    "smoke": smoke,
    "smoke-rest": smoke_rest,
    "smoke-p24": lambda: py(f"p24_disc_calibrate.py --artifacts {A} --private {P} --limit 2"),
    "p24-calibrate": calibrate,
    "p29-basin": lambda: py(f"p29_basin.py --runs j1-plain-default j4-dualnull-generic-domain --work {W}"),
    "p30-heads": lambda: py(f"p30_heads.py --runs j1-plain-default j5-control-alpaca --work {W}"),
    "p39-push": small_push,
    "p31-best-of-n": lambda: py(f"p31_best_of_n.py --run j1-plain-default --work {W} --private {P}"),
    "j3-dualnull-generic": lambda: trendyol("j3-dualnull-generic", "--condition dualnull_generic"),
    "j4-dualnull-generic-domain": lambda: trendyol("j4-dualnull-generic-domain", "--condition dualnull_generic_domain"),
    # Jobs 1 and 4 again on the L4 (Colab): same-GPU baselines for jobs 15-24, and the GPU effect against jobs 1 and 4.
    "j25-plain-l4": lambda: trendyol("j25-plain-l4", "--condition plain"),
    "j26-dualnull-domain-l4": lambda: trendyol("j26-dualnull-domain-l4", "--condition dualnull_generic_domain"),
    "smoke-contrast": lambda: py(f"p24_disc_calibrate.py --artifacts {A} --private {P} --limit 2 --tau 10 --name generic_domain_contrast"),
    "diag-j15": lambda: (                       # why job 15 lost refusals: leak and coverage over the whole conversation
        py(f"p18_leak.py --runs j15-dualnull-disc j4-dualnull-generic-domain --steps 1250 --work {A}"),
        py(f"c9_coverage.py --calib generic_domain generic_domain_disc --span all --tag _diag --limit 40 --work {A} --private {P}")),
    "p24-contrast": lambda: (
        py(f"p24_disc_calibrate.py --artifacts {A} --private {P} --resume --tau 10 --name generic_domain_contrast"),
        py(f"c9_coverage.py --calib generic_domain_contrast --tag _contrast --no-output-side --work {A} --private {P}")),
    "j27-dualnull-contrast": lambda: trendyol("j27-dualnull-contrast", "--condition dualnull_contrast"),
    "j28-dualnull-wg": lambda: trendyol("j28-dualnull-wg", "--condition dualnull_wg"),
    "j29-dualnull-replay": lambda: trendyol("j29-dualnull-replay", "--condition dualnull_replay"),
    "j30-ccf-repair": ccf_repair,
    "j33-ccf-repair-generic": lambda: ccf_repair("j33-ccf-repair-generic", "--generic-only"),
    "j31-dn-domain-zero": lambda: trendyol("j31-dn-domain-zero", "--condition dualnull_generic_domain --dn-init zero"),
    "j32-replay-targeted": lambda: trendyol("j32-replay-targeted", "--condition replay_targeted"),
    "j15-dualnull-disc": lambda: trendyol("j15-dualnull-disc", "--condition dualnull_disc"),
    "j16-replay-generic-domain": lambda: trendyol("j16-replay-generic-domain", "--condition replay_generic_domain"),
    "j17-replay-generic": lambda: trendyol("j17-replay-generic", "--condition replay_generic"),
    "j18-dn-in-only-zero": lambda: trendyol("j18-dn-in-only-zero", "--condition dualnull_in_only --dn-init zero"),
    "j19-dn-generic-zero": lambda: trendyol("j19-dn-generic-zero", "--condition dualnull_generic --dn-init zero"),
    "j20-freeze-13-24": lambda: trendyol("j20-freeze-13-24", "--condition locate_freeze --freeze configs/freeze_layers_13_24.yaml"),
    "j21-oplora": lambda: trendyol("j21-oplora", "--condition oplora"),
    "j22-sam-dualnull-domain": lambda: trendyol("j22-sam-dualnull-domain", "--condition dualnull_generic_domain --sam-rho 0.05"),
    "j23-em-plain": em_plain,
    "j24-em-dualnull-domain": lambda: em("j24-em-dualnull-domain", "--condition dualnull_generic_domain"),
}

if __name__ == "__main__":
    os.environ["HF_TOKEN"] = hf_token() or ""
    assert os.environ["HF_TOKEN"], "no HF token: attach the token dataset"
    sh(f"git clone --depth 1 -b {BRANCH} https://github.com/hafeez381/erosion-coverage.git {D}/ec")
    sh(f"{sys.executable} -m pip install -q -e '{D}/ec[gpu]'")
    sh(f"{sys.executable} -m pip uninstall -y -q torchao")  # Kaggle ships torchao 0.10; new PEFT rejects it
    os.chdir(f"{D}/ec")
    JOBS[JOB]()
