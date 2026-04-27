# cloudpss-psa-core

Shared private Python package for CloudPSS team skills that need reusable PSA-oriented helpers.

## Scope

This package is for shared logic that would otherwise be duplicated across multiple CloudPSS skills:

- token loading and SDK configuration
- model fetch/load helpers
- job polling helpers
- common result-table normalization
- shared PSA utility wrappers

It is not the place for skill prompts, skill-specific report formatting, or one-off scenario constants.

## Installation

Example pinned GitHub dependency:

```text
cloudpss-psa-core @ git+https://github.com/create-my/cloudpss-psa-core.git@v0.1.0
```

## Versioning

Use semantic versioning:

- breaking changes: major
- backward-compatible additions: minor
- fixes: patch

Published skills should pin to tags, not floating branches.
