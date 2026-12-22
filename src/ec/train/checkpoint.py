"""Off-VM copies: upload to a private Hugging Face repo and verify the sha256 on the Hub."""
import hashlib
import os

from huggingface_hub import HfApi, hf_hub_download


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def push(path: str, repo: str, path_in_repo: str | None = None) -> str:
    """Upload `path` to private `repo` and raise unless the Hub copy has the same sha256.

    Never delete the local file before this returns.
    """
    api, name, local = HfApi(), path_in_repo or os.path.basename(path), sha256(path)
    # Creating a repo needs more rights than writing to one: a member with write access (or a token scoped to
    # the org's repos) gets 403 from create_repo even with exist_ok=True. Only create the repo when it is missing.
    if not api.repo_exists(repo):
        api.create_repo(repo, private=True)
    api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo)
    info = api.get_paths_info(repo, [name])[0]
    # LFS files carry their sha256; small files are stored in git, so download and hash them.
    remote = info.lfs.sha256 if info.lfs else sha256(hf_hub_download(repo, name, force_download=True))
    if remote != local:
        raise RuntimeError(f"sha256 mismatch for {repo}/{name}: local {local}, hub {remote}")
    return local


def pull_latest(repo: str, prefix: str, local_dir: str, pattern: str = "ckpt_step"):
    """Download the highest-step `<prefix>/ckpt_step*.pt` from `repo` and verify its sha256 against the Hub.
    Returns the local path, or None if the repo has no checkpoint under `prefix`."""
    api = HfApi()
    try:
        files = [f for f in api.list_repo_files(repo) if f.startswith(f"{prefix}/{pattern}") and f.endswith(".pt")]
    except Exception:
        return None
    if not files:
        return None
    name = max(files)  # zero-padded step numbers sort correctly
    path = hf_hub_download(repo, name, local_dir=local_dir, force_download=True)
    info = api.get_paths_info(repo, [name])[0]
    if info.lfs and info.lfs.sha256 != sha256(path):
        raise RuntimeError(f"sha256 mismatch for downloaded {repo}/{name}")
    return path
