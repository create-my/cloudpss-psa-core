# Compatibility Strategy

## Goal

Allow old PSA-based skill scripts to keep imports like:

```python
from psa.tool_box.PowerSystemAnalysis import PowerSystemAnalysis
```

while contributors install the dependency from:

```text
cloudpss-psa-core @ git+https://github.com/create-my/cloudpss-psa-core.git@v0.2.0
```

## Naming Layers

- GitHub repository: `cloudpss-psa-core`
- Python distribution name: `cloudpss-psa-core`
- Python import name: `psa`

These names do not need to be identical.

## What Is Included

- `psa.tool_box`
- `psa.utils`
- `psa.tool_box.saSource.json`
- existing `cloudpss_psa_core` helper surface

## What Is Not Forced By Default

- MCP runtime dependencies are not required unless users install the `mcp` extra
- batch orchestration dependencies such as `ray` are not required unless users install the `batch` extra

## Migration Rule For Skills

For old PSA-derived skills:

1. keep import paths unchanged
2. replace local repo dependency assumptions with `requirements.txt`
3. pin the GitHub package to an immutable tag

Only rewrite imports if there is a specific design reason to leave the compatibility layer.
