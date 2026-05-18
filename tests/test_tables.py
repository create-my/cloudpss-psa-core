from pathlib import Path


def test_sa_source_json_exists():
    assert Path("src/psa/tool_box/saSource.json").exists()
