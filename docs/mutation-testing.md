# Mutation Testing

Mutation testing changes the code one small step at a time (a `>` becomes
`>=`, a string becomes empty, an entry is dropped) and runs the tests against
each change. A change the tests do not notice, a survivor, shows behavior that
no test checks. This repository uses [fermut](https://pypi.org/project/fermut/)
0.9.1 or later.

## Scope

Mutation testing covers the helper modules only:

- `api_key_utils.py`
- `api_retry_utils.py`
- `local_gguf_utils.py`
- `prompt_language_utils.py`
- `qwen_api_models.py`
- `qwen_api_utils.py`

The node modules (`qwen_nodes.py`, `wan_nodes.py`, `vision_llm_node.py`) are
out of scope. Most of their code loads GGUF models, calls the DashScope API or
converts ComfyUI images, which the tests cannot reach without a model, a key or
ComfyUI. Their survivors would be nearly all that code. Check it by hand
instead (see "Manual Validation" in `CLAUDE.md`). `import_utils.py` only adds a
directory to `sys.path` and is out of scope too.

## Running

Run `tools/run-mutation.ps1` (PowerShell 7). It tests the committed code in a
clone under the temporary directory, never the working tree:

- fermut copies the project it tests. Run in the repository, it could copy the
  untracked `api_key.txt`. The clone holds committed files only, and the script
  stops if `api_key.txt` is in it.
- In fermut's copy, pytest imports the repository root as a package before any
  `conftest.py` runs, and the package imports the node modules. The script puts
  stand-ins for `comfy`, `comfy.utils`, `comfy_execution.graph`,
  `folder_paths` and `node_helpers` on `PYTHONPATH`, and the `llama_cpp` DLL
  directories of the `-Python` environment on `PATH`.

Commit a change before testing it. The script reuses its clone between runs, so
fermut reuses its result cache.

| Mode | Tests | Time |
| --- | --- | --- |
| `-Mode Diff` (default) | Lines changed since `-Base` (default: the upstream branch), when a helper module changed | Under 1 minute for a small change |
| `-Mode Full` | Every line of each helper module, one module at a time | About 15 minutes |

The script prints the survivors and killed mutants per helper module. Diff mode
also mutates the changed lines of node modules, tests and `conftest.py`, since
fermut has no option to skip a file; the summary leaves them out.

## When to Run

Run Diff mode after committing and before pushing, when the unpushed commits
change a helper module. The script ends at once, without running fermut, when
none changed.

Run Full mode once per release, before the release commit, and update the
baseline as described below.

ComfyUI-LLM-Session runs fermut on uncommitted changes, before committing. This
repository runs it after committing because the clone that keeps `api_key.txt`
out holds committed code only.

## Sorting Survivors

For each survivor, decide which of these it is:

- **A gap**: the mutant changes what a helper returns, raises, sends or
  retries, and no test notices. Add a test named after the behavior it checks,
  such as `test_transient_status_codes_are_retried`.
- **Equivalent**: the mutant cannot change the result. For example a default
  argument that every caller passes, or `None` that becomes `""` where only its
  truth value is read. Leave it.
- **Message or prompt text**: the mutant changes only the wording of an error,
  a console message or a system prompt. Leave it, unless the wording is the
  behavior.

Do not add a test only to kill a mutant: a test that pins how the code is
written, rather than what it does, makes refactoring harder.

A survivor on any of these is always a gap, except one that changes only
message text:

- the retryable status codes or transient error names in `api_retry_utils.py`,
  or the backoff, jitter, cap and `Retry-After` limits of the retry delay;
- the model IDs, labels, vision capability, endpoint or thinking control in
  `qwen_api_models.py`, which saved workflows and API calls depend on;
- the Unicode ranges and the output-language checks in
  `prompt_language_utils.py`.

## Accepted Survivors

A full run of the helper modules as released in v1.0.17, with the tests of
2026-12-06, had 53 survivors of 1265 mutants (score 94.1%; 370 skipped by the
type check, 11 timed out). By module: `api_key_utils` 0, `api_retry_utils` 20,
`local_gguf_utils` 7, `prompt_language_utils` 16, `qwen_api_models` 6 and
`qwen_api_utils` 4. They are of these kinds:

| Kind | Survivors | Why they stay |
| --- | ---: | --- |
| Equivalent | 29 | For example a default argument that no caller leaves out, `None` that becomes `""` where only its truth value is read, `range(1, attempts + 1)` that becomes `+ 2` where `attempt >= attempts` ends the loop first, `count=1` on a pattern anchored with `\A`, or `split(" (", 1)` that splits on whitespace instead. |
| Message and prompt text | 22 | Error and console wording, and the wording of the language-correction system prompts. |
| `@dataclass(frozen=True)` | 2 | Nothing assigns to a `QwenAPIModel` after it is made; a test for it would pin how the class is written. |

## Updating the Baseline

In a release, after the Full run:

1. Sort every survivor that is not of a kind in the table, or that makes a kind
   larger than its count. Add the tests for the gaps and run Full mode again.
2. When the counts or the kinds have changed, update the table and the sentence
   above it (version, date, counts and score) in the release commit.

A later full run that has more survivors than the table, or survivors of
another kind, has a gap to sort.
