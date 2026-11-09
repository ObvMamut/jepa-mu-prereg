# `--frozen`: never re-lock; the committed uv.lock is the reproduction contract.
.PHONY: check
check:
	uv run --frozen ruff check . && uv run --frozen ruff format --check . && uv run --frozen pytest -q
