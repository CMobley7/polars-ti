# `polars-ti` Agent Instructions

User-global engineering standards apply (strict static typing, Red/Green/Refactor TDD,
Library-First, YAGNI, Ruff lint/format, no bare catches). Read actual repo state before
acting. Separate Git repository: commit only local `polars-ti` work under authority;
never `git push`, rewrite history, or use `[skip ci]`.

## Stock Polars & Indicator Scope (December 12, 2026 Reset)

1. **Stock Polars only:** Build and test exclusively against stock upstream Polars (`2.2.0`
   local / `2.1.0`+`2.2.0` CI). **Never** fork Polars, vendor custom Polars Rust builds,
   or compile custom manylinux wheels.
2. **Engine fixes (`KDJ`, `Vortex`, `CHOP`, `TTM Trend`):** Fix numerical/window bugs
   cleanly in `polars-ti` (Python, Numba, TA-Lib, or exact-window helpers). Waive cosmetic
   malformed-input error-text diffs and non-essential Polars expression-serialization
   edge cases unless a real reachable indicator contract fails.
3. **Zero Pandas at runtime:** Preserve the strict runtime pandas purge enforced in
   `scripts/check.sh`.

## Quality Gates & Host Execution

- **Full gate (from `polars-ti/`):** `./scripts/check.sh` (or `--fast` offline, `--fix`
  for safe Ruff fixes). Verifies `uv lock --check`, Ruff lint/format, `mypy --strict`,
  `compileall`, pandas purge, `pytest` with `>=90%` coverage, and `pip-audit`.
  Expected closing line: `"All gates passed."`
- **Targeted tests (TDD & review lanes):** `uv run --extra test pytest <path_or_selector> -q`.
  Review lanes never run the full suite.
- **Host sharing on `infinati`:** Short bounded engineering tests (`<5 min`, bounded
  CPU/RAM) run concurrently alongside other host work whenever `free -g` shows `>16 GiB`
  RAM and `df -BG .` shows `>20 GiB` free disk.

## Canonical Review & Role Contracts

Canonical workflow rules, model bindings, Arc-adapted `T1–T6` rubric (fix all found;
exact-fix re-verify `T1–T3` only; stop once zero `T1–T3` remain), and reusable role
templates live in the main `polars-ti-ml` checkout:
- [Review protocol](../polars-ti-ml/docs/multi-market/review-protocol.md)
- [Workflow roles](../polars-ti-ml/docs/multi-market/workflow/roles/README.md)
- [M10 gates](../polars-ti-ml/.agents/skills/m10-gates/SKILL.md)
- [Live continuation state](../polars-ti-ml/data/m10-v1/m04-14-continuation/RUN-STATE.md)
