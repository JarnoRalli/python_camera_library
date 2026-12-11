# AGENTS.md

This document is the operational contract for AI agents working in this repository.

## 1. Source of Truth
Read before acting. Do not implement features, APIs, or configuration changes that contradict these:
- `pyproject.toml` → Package metadata, dependencies, build configuration, and locked linter/type-checker settings.
- `./conda/` → Conda environment specifications.
- `README.md` & `./documentation/` → Public API design, mathematical specifications, and architectural conventions.

## 2. Operating Principles & Scope
- **Plan & Explain Before Code:** Before editing any files, present a concise `PLAN` and a clear explanation of the proposed solution:
  - **Task Summary:** What problem is being solved and why.
  - **Context Files:** Files inspected and exact files to be modified.
  - **Proposed Solution:** Explain the technical design, key mathematical or API choices, and specific changes in 3–5 concrete bullets.
- **Ask for Confirmation:** After explaining the proposed solution, stop and ask the user for confirmation before modifying files (unless the user explicitly instructed to apply changes immediately).
- **Decisive Standards Compliance:** Do not ask whether to follow repository standards or offer non-compliant shortcuts (such as leaving bare `NDArray` annotations). Bringing all functions, methods, and classes in **modified files** into full concrete typing and `numpydoc` compliance is mandatory and must be included in the proposed plan by default.
- **No Tool-Config Weakening:** Do not relax, remove, overwrite, or bypass linter, type-checker, or docstring validation rules in `pyproject.toml` or `.pre-commit-config.yaml` (or add blanket `# type: ignore` / `# noqa` suppressions) to make checks pass. Fix the underlying Python code instead.
- **When Blocked:** If blocked or uncertain due to ambiguous requirements or missing specifications, STOP. State the blocker, list missing details, propose 1–2 concrete alternatives, and ask for clarification. Do not guess.

## 3. Anti-Hallucination & Research Rules
- **Version Check:** Verify declared and installed package versions in `pyproject.toml`, `./conda/`, or the active Conda environment before implementation.
- **Research Output Required:** When using third-party scientific libraries, output a brief Research Summary:
  - Library & version
  - Specific API methods used
  - Source (official docs or verified local code)
- **Strict API Guarantee:** Do not guess or infer unverified function signatures, array axis conventions, or mathematical defaults. Inspect local source code or ask if uncertain.

## 4. Code Quality, Typing & Documentation
- **Type Hints (All Code):**
  - Annotate all public and private function/method signatures and class attributes (PEP 484+).
  - **Bare `NDArray` is forbidden.** Parameterize every array annotation with a concrete dtype:
    - `NDArray[np.float64]` for camera intrinsics/extrinsics ($K, R, t$), homographies, calibration parameters, and solver outputs.
    - `NDArray[np.floating]` (or `NDArray[np.float32 | np.float64]`) for geometry/projection routines that accept both single- and double-precision inputs.
    - `NDArray[np.uint8]`, `NDArray[np.bool_]`, or `NDArray[np.intp]` for image buffers, validity masks, and pixel indices.
    - `NDArray[Any]` is forbidden in numerical kernels and allowed only in dtype-agnostic array utilities (e.g., reshaping/batching helpers).
  - Use `ArrayLike` only at high-level entry points that immediately coerce inputs via `np.asarray`.
  - Avoid `Any` and untyped `dict`s in core logic. Use `@dataclass` or `pydantic.BaseModel` for configuration and validation boundaries.
- **NumPy-Style Docstrings (`numpydoc`):**
  - **Public API (modules, classes, methods, functions):** Full `numpydoc` docstrings required—imperative one-line summary, `Parameters` (with array shapes and physical units), `Returns`, `Raises`, and `Notes` / `References` for equations or algorithms. Classes must document `Attributes`.
  - **Private helpers (`_name`):** One-line imperative summary required; include `Parameters` / `Notes` when array shapes or mathematical assumptions are non-obvious.
- **Modularity:** Keep numerical kernels pure and decoupled from file I/O.

## 5. Execution, Environment & Testing Workflow
- **Environment Specs:**
  - Directory: `./conda/`
  - Activate the project Conda environment defined in `./conda/` before running tests or hooks.
- **Testing:** Run `pytest` to verify unit tests, edge cases, and numerical accuracy (`np.allclose` / `np.testing`).
- **Pre-commit & Static Analysis:**
  - For incremental single-file tasks where legacy modules have not yet been migrated, verify modified files with `pre-commit run --files <modified_files>` and `mypy <modified_files>`.
  - For repository-wide tasks, run `pre-commit run --all-files` and fix any reported `ruff`, `mypy`, or `numpydoc` errors in the source files rather than editing tool configurations.

## 6. Security
- Do not commit API keys, credentials, tokens, or sensitive local paths/data into the repository.
- Stop and alert the developer immediately if secrets, potential data leaks, or unsafe practices (e.g., untrusted `pickle` or `eval` usage) are detected.

## 7. Definition of Done
A task is complete ONLY if:
1. Public classes, methods, and functions in touched files have complete `numpydoc` docstrings matching their exact parameter names, and private helpers have at least a one-line imperative docstring.
2. All public and private signatures in touched files use explicit type hints with concrete `NDArray[...]` dtypes (zero bare `NDArray` annotations).
3. Code changes are strictly scoped to the prompt with no weakening of `pyproject.toml` or `.pre-commit-config.yaml` validation rules.
4. `pytest` passes for existing and newly added tests.
5. `pre-commit` (`ruff`, `mypy`, and `numpydoc` checks) passes with zero errors on all modified files (or all files for repo-wide tasks).
6. Before declaring completion, run `git diff -- pyproject.toml .pre-commit-config.yaml` and include the exact command output in the final response to prove tool configurations were not altered.
