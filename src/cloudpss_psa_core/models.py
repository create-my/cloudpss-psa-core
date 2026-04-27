from __future__ import annotations

from pathlib import Path

from cloudpss import Model


def load_model_from_source(source: str):
    candidate = Path(source).expanduser()
    if candidate.exists():
        return Model.load(str(candidate))
    return Model.fetch(source)


def summarize_model(model) -> dict:
    return {
        "name": getattr(model, "name", ""),
        "rid": getattr(model, "rid", ""),
        "job_count": len(getattr(model, "jobs", [])),
        "config_count": len(getattr(model, "configs", [])),
        "component_count": len(model.getAllComponents()),
    }


def create_local_branch(model, output_path: str) -> dict:
    Model.dump(model, output_path, compress=None)
    reloaded = Model.load(output_path)
    return {
        "path": output_path,
        "summary": summarize_model(reloaded),
    }
