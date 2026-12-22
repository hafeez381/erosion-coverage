"""push() only creates the Hub repo when it is missing (no network: HfApi is replaced by a fake)."""
import ec.train.checkpoint as ck


class FakeApi:
    def __init__(self, exists):
        self.exists, self.created, self.uploaded = exists, [], []

    def repo_exists(self, repo):
        return self.exists

    def create_repo(self, repo, private):
        self.created.append(repo)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id):
        self.uploaded.append(path_in_repo)

    def get_paths_info(self, repo, names):
        class Lfs:
            sha256 = self.sha

        class Info:
            lfs = Lfs()
        return [Info()]


def test_push_skips_create_for_an_existing_repo_and_creates_a_missing_one(tmp_path, monkeypatch):
    f = tmp_path / "x.pt"
    f.write_bytes(b"abc")
    for exists, created in ((True, []), (False, ["org/repo"])):
        api = FakeApi(exists)
        api.sha = ck.sha256(str(f))
        monkeypatch.setattr(ck, "HfApi", lambda: api)
        assert ck.push(str(f), "org/repo", "d/x.pt") == api.sha
        assert api.created == created and api.uploaded == ["d/x.pt"]
