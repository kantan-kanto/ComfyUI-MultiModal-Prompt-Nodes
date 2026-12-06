# AGENTS.md

Rules that every change to ComfyUI-MultiModal-Prompt-Nodes must follow. Each
rule here can be checked against a diff.

## Saved-Workflow Compatibility

- Do not rename or remove the node classes `VisionLLMNode`,
  `QwenImageEditPromptGenerator` or `WanVideoPromptGenerator`, their
  `INPUT_TYPES` keys, their `RETURN_TYPES`, or their choice labels. Saved
  ComfyUI workflows depend on them. A change that must alter one of them is its
  own commit and is recorded in `CHANGELOG.md`.
- Removing a Qwen API model ID that users could select is recorded in
  `CHANGELOG.md` with the reason, such as the model's retirement.

## Module Boundaries

- `api_key_utils.py`, `api_retry_utils.py`, `prompt_language_utils.py`,
  `qwen_api_models.py` and `qwen_api_utils.py` import only the standard library
  and each other. They must not import ComfyUI modules (`folder_paths`,
  `comfy.*`, `node_helpers`, `comfy_execution`), `torch`, `dashscope`,
  `llama_cpp`, `numpy` or `PIL`, so tests can import them without ComfyUI.
- A node module imports these helper modules with the existing pattern: a
  relative import (`from .module import ...`) inside `try`, and the same import
  without the dot in `except ImportError`.
- The selectable Qwen API models, their vision capability and their retirement
  notices are defined only in `qwen_api_models.py`. Node files read that
  registry instead of keeping their own model lists.
- `VISION_API_MODEL_IDS` in `web/mmproj_filter.js` is the one copy the frontend
  needs. A change to the vision models in `qwen_api_models.py` makes the same
  change there in the same commit; `tests/test_qwen_api_models.py` checks that
  the two match.
- Cloud API calls are retried only through `call_with_retry` in
  `api_retry_utils.py`. Do not add a separate retry loop.
- `backends/` is an empty placeholder. Do not put working code there unless the
  change is the refactor that moves code into it.

## API Keys

- The DashScope API key is read only from `api_key.txt`, located with
  `resolve_api_key_path` beside the node module. Do not add another location,
  and do not write to that file.
- Never print, log, or include an API key in an error message or a returned
  value.

## Errors and Logging

- Do not use a bare `except:` in new or changed code. Use `except Exception:`
  or a narrower type.
- Console messages use `print()` with a bracketed source prefix, such as
  `[Vision LLM Node]`, `[GGUFModelManager]` or `[Warning]`.
- An error shown to the user names what failed and what the user can do, such
  as a missing mmproj file or a text-only model selected in a vision mode.

## Tests

- A change to a helper module, to model or mmproj detection, to language
  routing, or to API model filtering adds or updates a test under `tests/` in
  the same commit.
- Tests are `unittest.TestCase` classes. They run without ComfyUI, network
  access, model files or an API key: stub ComfyUI and optional modules through
  `sys.modules` as `tests/test_wan_language_routing.py` does, and mock API calls.
- A bug fix adds a test whose name states the condition that used to fail.
- A change to the retryable status codes or transient error names in
  `api_retry_utils.py`, or to the model IDs, labels or capabilities in
  `qwen_api_models.py`, updates the tests that pin them in the same commit. A
  mutation-testing survivor on them is a missing test unless it changes only
  message text. See `docs/mutation-testing.md`.

## Documentation and Releases

- A user-visible change adds an entry under `## [Unreleased]` in
  `CHANGELOG.md` in the same commit.
- A release commit sets the same version in `pyproject.toml` and in
  `__version__` in `__init__.py`, moves the `[Unreleased]` entries under the new
  version heading with the release date, and updates the release summary at the
  top of `README.md`.
- A change to installation, model placement or API key setup updates the
  matching section of `README.md`.

## Commit Messages

- One imperative sentence that describes every change in the commit, such as
  `Add local Qwen3.8 GGUF support with Qwen35 handler routing and regression
  tests.` No `area:` prefix and no body.
