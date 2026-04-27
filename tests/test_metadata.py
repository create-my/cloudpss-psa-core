from pathlib import Path


def test_pyproject_exists():
    assert Path("pyproject.toml").exists()
