from pathlib import Path

from t1rl.vla.server import _resolve_local_model_path


def test_resolve_checkpoint_path_from_repo_root(tmp_path):
    model = tmp_path / "large_files" / "hf_cache" / "snapshot"
    model.mkdir(parents=True)

    resolved = _resolve_local_model_path("../large_files/hf_cache/snapshot", tmp_path)

    assert Path(resolved) == model.resolve()


def test_leave_hub_model_id_unchanged(tmp_path):
    model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    assert _resolve_local_model_path(model_id, tmp_path) == model_id
