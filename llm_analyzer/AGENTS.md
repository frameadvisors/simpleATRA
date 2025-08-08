# Agent Instructions

This file provides instructions for AI agents working with this codebase.

## Development Setup

The development environment is managed by Poetry. To install all dependencies, including development dependencies, run:

```bash
make dev-install
```

## Running Tests

The project uses pytest for testing. To run the test suite, use the Makefile target:

```bash
make run-tests
```

This will run all files matching `tests/test_*.py`.

## Linting

This project uses `ruff` for linting. To check the code for linting errors, use the Makefile target:

```bash
make run-linter
```

Please ensure all new code passes the linter before submitting.
