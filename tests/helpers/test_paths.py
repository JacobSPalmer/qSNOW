from pathlib import Path

import pytest

from qsnow.helpers.paths import get_data_dir, set_data_dir, using_data_dir


@pytest.fixture
def no_override(monkeypatch):
    """No `set_data_dir` override and no environment variable."""
    monkeypatch.delenv("QSNOW_DATA_DIR", raising=False)
    set_data_dir()
    yield
    set_data_dir()


class TestDataRoot:
    def test_default_is_qsnow_data_in_the_working_directory(
        self, no_override, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        assert get_data_dir() == tmp_path / "qsnow_data"

    def test_default_follows_the_working_directory(
        self, no_override, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path / "elsewhere")
        assert get_data_dir() == tmp_path / "elsewhere" / "qsnow_data"

    def test_environment_variable_overrides_the_default(
        self, no_override, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("QSNOW_DATA_DIR", str(tmp_path / "env"))
        assert get_data_dir() == tmp_path / "env"

    def test_set_data_dir_overrides_the_environment_until_reset(
        self, no_override, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("QSNOW_DATA_DIR", str(tmp_path / "env"))
        set_data_dir(tmp_path / "explicit")
        assert get_data_dir() == tmp_path / "explicit"
        set_data_dir()
        assert get_data_dir() == tmp_path / "env"

    def test_using_data_dir_restores_the_unset_default(
        self, no_override, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        with using_data_dir(tmp_path / "block"):
            assert get_data_dir() == tmp_path / "block"
        monkeypatch.chdir(Path(tmp_path).parent)
        assert get_data_dir() == Path(tmp_path).parent / "qsnow_data"

    def test_nothing_is_written_at_import_or_lookup(
        self, no_override, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        get_data_dir()
        assert not (tmp_path / "qsnow_data").exists()
