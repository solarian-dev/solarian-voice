import pytest


@pytest.fixture
def bundled_skill_config(tmp_path, monkeypatch):
    """Skills read this yaml, not whatever project the shell is in."""
    conf = tmp_path / "conf"
    (conf / "skills").mkdir(parents=True)
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(conf))
    return conf / "skills"
