# Verification results — December 30, 2026

Recorded: 2026-12-30 15:57 CST (America/Chicago, local clock).
Base commit: `b53f4e30fdbe1bbd0e7d458604804aa94b84f3fe`. Tests cover the working changes on branch `grok/develop-and-evidence`, before the evidence commit.

## Change

Added `--groups` to report calibration and selective risk for labeled subgroups while keeping one global abstention threshold.

## Results

| Command (from repository root) | Tests | Result | Exit code |
|---|---:|---|---:|
| `python3 -m unittest discover -s tests -v` | 67 | 67 passed, 0 skipped, 0 failed | 0 |

Baseline: 64 tests. Final: 67 tests (3 added).

## Environment and limitations

- Linux; Python 3.13.5.
- Subgroup results are descriptive and do not guarantee performance on new data.
- No paid API calls were made.
