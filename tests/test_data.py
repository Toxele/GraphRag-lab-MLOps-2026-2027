from pathlib import Path

from graphrag.infrastructure.data import read_json, write_json


def test_atomic_write_retries_temporary_windows_reader_lock(tmp_path, monkeypatch):
    destination = tmp_path / "state.json"
    write_json(destination, {"old": True})
    original = Path.replace
    attempts = []

    def locked_once(source, target):
        attempts.append(source)
        if len(attempts) == 1:
            raise PermissionError("reader holds target")
        return original(source, target)

    monkeypatch.setattr(Path, "replace", locked_once)
    write_json(destination, {"new": True})
    assert read_json(destination) == {"new": True}
    assert len(attempts) == 2
    assert not list(tmp_path.glob("*.tmp"))
