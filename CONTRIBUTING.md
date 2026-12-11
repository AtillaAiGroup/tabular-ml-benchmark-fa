# Contributing

Thank you for considering a contribution.

## Development setup

```bash
git clone https://github.com/AtillaAiGroup/tabular-ml-benchmark-fa.git
cd tabular-ml-benchmark-fa
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Ground rules

1. **Tests first.** Every behavioural change ships with a test. The full suite
   must pass locally before you open a pull request.
2. **No fabricated numbers.** Benchmarks, accuracies and dataset sizes in code,
   docs or PR descriptions must be reproducible from the repository itself.
3. **Type hints and docstrings** on every public function.
4. Keep the core dependency-light; heavy or optional integrations belong behind
   an extra in `pyproject.toml`.
5. Persian text in tests is welcome — please add a short English comment
   explaining what the fixture means.

## Pull requests

- One logical change per PR, with a clear title.
- Update `CHANGELOG.md` under *Unreleased*.
- CI (pytest on Python 3.10–3.12) must be green.

## Reporting issues

Please include a minimal reproducible example. For Persian-text bugs, paste the
exact input string (not a screenshot) so the failing code points are visible.
