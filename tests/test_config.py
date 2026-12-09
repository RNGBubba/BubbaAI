import pytest

from bubba.config import CORE_1_785B, CORE_154M, ModelConfig, ProjectPaths, resolve_config


def test_release_parameter_count():
    assert CORE_1_785B.param_count() == 1_785_312_768
    assert 1.7e9 <= CORE_1_785B.param_count()


def test_dev_parameter_count_is_154m():
    assert CORE_154M.param_count() == 154_159_872


def test_kv_arithmetic_at_256k():
    per_token = CORE_1_785B.kv_bytes_per_token(2)
    assert per_token == 36_864  # 36 KiB, blueprint arithmetic
    assert CORE_1_785B.kv_bytes_at(262_144, 2) == 36_864 * 262_144
    assert CORE_1_785B.kv_bytes_at(262_144, 1) == 36_864 * 262_144 // 2


def test_kv_exceeds_context_is_rejected():
    with pytest.raises(ValueError):
        CORE_1_785B.kv_bytes_at(262_145)


def test_geometry_validation():
    with pytest.raises(ValueError):
        ModelConfig(hidden_size=1536, num_attention_heads=12, head_dim=64)
    with pytest.raises(ValueError):
        ModelConfig(num_key_value_heads=20, num_attention_heads=12)
    with pytest.raises(ValueError):
        ModelConfig(tie_word_embeddings=False)


def test_config_roundtrip(tmp_path):
    path = tmp_path / "config.json"
    CORE_1_785B.save(path)
    loaded = ModelConfig.load(path)
    assert loaded == CORE_1_785B
    assert resolve_config("core-1.785b") == CORE_1_785B


def test_project_paths_live_under_root(tmp_path):
    paths = ProjectPaths.from_env(tmp_path)
    assert paths.store == tmp_path.resolve() / "store"
    assert paths.vault == tmp_path.resolve() / "vault"
    paths.ensure()
    assert paths.reports.is_dir()
