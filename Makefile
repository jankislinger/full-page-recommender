.PHONY: format lint lint-fix test docs docs-serve

check: lint test

format:
	cargo fmt
	uv run ruff format

lint:
	cargo fmt --check
	cargo clippy
	uv run ruff format
	uv run ruff check
	uv run ty check
	uvx --from editorconfig-checker ec

lint-fix: format
	cargo fix --allow-dirty
	cargo clippy --fix --allow-dirty
	uv run ruff check --fix --unsafe-fixes

test:
	cargo test
	maturin develop
	uv run pytest

docs:
	uv run --all-extras zensical build --clean --strict

docs-serve:
	uv run --all-extras zensical serve --strict
