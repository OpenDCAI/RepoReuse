"""Tests for the HuggingFace Hub hook.

Nothing here touches the network: `_materialise` is driven with a local
directory standing in for a downloaded snapshot, which is exactly what
`snapshot_download` returns.
"""
import shutil
import tarfile
import zipfile

import pytest

from evalkit import bench, hub

from .test_bench import make_benchmark


def test_repo_id_is_required_and_has_no_default(monkeypatch):
    monkeypatch.delenv(hub.ENV_VAR, raising=False)
    with pytest.raises(SystemExit, match="no dataset specified"):
        hub._resolve_repo_id(None)
    with pytest.raises(SystemExit, match="no dataset specified"):
        hub._resolve_repo_id("   ")


def test_repo_id_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv(hub.ENV_VAR, "someone/RepoReuse")
    assert hub._resolve_repo_id(None) == "someone/RepoReuse"
    assert hub._resolve_repo_id("other/pkg") == "other/pkg"


def test_materialise_copies_a_directory_snapshot(tmp_path):
    snapshot = make_benchmark(tmp_path / "snap")
    dest = tmp_path / "out" / "RepoReuse"
    hub._materialise(snapshot, dest, force=False)
    # a real copy, not a link into a cache that may be garbage-collected
    assert not dest.is_symlink()
    assert bench.load_benchmark(dest).identity["id"] == "RepoReuse"


def test_materialise_unwraps_a_single_nested_directory(tmp_path):
    """Hub repos commonly wrap the payload in one directory."""
    inner = make_benchmark(tmp_path / "snap" / "wrapper")
    dest = tmp_path / "out" / "RepoReuse"
    hub._materialise(inner.parent, dest, force=False)
    assert (dest / "setup" / "repos.json").is_file()


@pytest.mark.parametrize("suffix", [".zip", ".tar.gz"])
def test_materialise_extracts_an_archived_package(tmp_path, suffix):
    root = make_benchmark(tmp_path / "staging")
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    archive = snapshot / f"RepoReuse{suffix}"
    if suffix == ".zip":
        with zipfile.ZipFile(archive, "w") as zf:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    zf.write(path, f"{root.name}/{path.relative_to(root)}")
    else:
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(root, arcname=root.name)

    dest = tmp_path / "out" / "RepoReuse"
    hub._materialise(snapshot, dest, force=False)
    assert bench.load_benchmark(dest).identity["id"] == "RepoReuse"


def test_materialise_refuses_a_traversing_archive_member(tmp_path):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    archive = snapshot / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../../escaped.txt", "nope")
    with pytest.raises(SystemExit, match="unsafe archive member"):
        hub._materialise(snapshot, tmp_path / "out" / "RepoReuse", force=False)
    assert not (tmp_path / "escaped.txt").exists()


def test_materialise_reports_an_unrecognisable_snapshot(tmp_path):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    (snapshot / "README.md").write_text("just a card\n")
    with pytest.raises(SystemExit, match="cannot find a task package"):
        hub._materialise(snapshot, tmp_path / "out" / "RepoReuse", force=False)


def test_materialise_will_not_clobber_without_force(tmp_path):
    snapshot = make_benchmark(tmp_path / "snap")
    dest = tmp_path / "out" / "RepoReuse"
    hub._materialise(snapshot, dest, force=False)
    (dest / "setup" / "sentinel").write_text("mine\n")

    with pytest.raises(SystemExit, match="already exists"):
        hub._materialise(snapshot, dest, force=False)
    assert (dest / "setup" / "sentinel").exists()

    hub._materialise(snapshot, dest, force=True)
    assert not (dest / "setup" / "sentinel").exists()


def test_download_validates_what_it_wrote(tmp_path, monkeypatch, capsys):
    """A package that fails validation must not be reported as usable."""
    snapshot = make_benchmark(tmp_path / "snap")
    monkeypatch.setattr(hub, "_snapshot", lambda repo_id, revision: snapshot)
    dest = tmp_path / "out" / "RepoReuse"
    args = type("Args", (), {"repo_id": "someone/RepoReuse", "dest": str(dest),
                             "revision": None, "force": False})()
    assert hub.download(args) == 0
    out = capsys.readouterr().out
    assert bench.load_benchmark(dest).identity["sha256"] in out

    # corrupt a gold file: its recorded digest no longer matches
    shutil.rmtree(dest)
    tampered = make_benchmark(tmp_path / "bad")
    (tampered / "mock" / "mock_task" / "gold" / "round1.py").write_text("def solve():\n    return 2\n")
    monkeypatch.setattr(hub, "_snapshot", lambda repo_id, revision: tampered)
    with pytest.raises(ValueError, match="gold sha256"):
        hub.download(args)
