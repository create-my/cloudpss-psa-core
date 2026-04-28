# cloudpss-psa-core

Shared private Python package for CloudPSS team skills that need reusable PSA-oriented runtime code.

## Scope

This repository now serves two purposes at the same time:

- publish a versioned dependency that skills can install from GitHub
- preserve legacy `psa.*` imports so existing PSA-based skill scripts do not need to be rewritten immediately

The practical compatibility contract is:

- distribution name: `cloudpss-psa-core`
- repository name: `cloudpss-psa-core`
- import path for migrated legacy scripts: `psa.tool_box...`

This package is for shared logic that would otherwise be duplicated across multiple CloudPSS skills:

- token loading and SDK configuration
- model fetch/load helpers
- job polling helpers
- common result-table normalization
- shared PSA toolbox runtime

It is not the place for skill prompts, skill-specific report formatting, or one-off scenario constants.

## Installation

Example pinned GitHub dependency:

```text
cloudpss-psa-core @ git+https://github.com/create-my/cloudpss-psa-core.git@v0.2.0
```

Example import after installation:

```python
from psa.tool_box.PowerSystemAnalysis import PowerSystemAnalysis
```

Optional dependency groups:

- `batch`: enables batch orchestration dependencies such as `ray`
- `mcp`: enables MCP server dependencies such as `fastmcp`

Examples:

```text
cloudpss-psa-core[batch] @ git+https://github.com/create-my/cloudpss-psa-core.git@v0.2.0
cloudpss-psa-core[mcp] @ git+https://github.com/create-my/cloudpss-psa-core.git@v0.2.0
```

## Package Layout

```text
src/
├─ psa/
│  ├─ tool_box/
│  └─ utils/
└─ cloudpss_psa_core/
```

- `psa/` is the compatibility runtime used by old PSA skill scripts
- `cloudpss_psa_core/` is the newer small helper surface that can still be used by newly designed skills

## Versioning

Use semantic versioning:

- breaking changes: major
- backward-compatible additions: minor
- fixes: patch

Published skills should pin to tags, not floating branches.
