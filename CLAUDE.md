# CLAUDE.md

@AGENTS.md

`AGENTS.md` above holds the code rules a diff is checked against; jev-lint reads
only that file. This file holds how to work here and is read only by Claude.

## Environment

- Python: `C:\ComfyUI\comfyui_venv_sycl\Scripts\python.exe`. Do not create
  another virtual environment.
- Before importing `llama_cpp` or running the tests, prepend the DLL directories
  to `PATH` for the current process (PowerShell 7):

  ```powershell
  $llamaDllDirs = @(
      'C:\ComfyUI\comfyui_venv_sycl\Lib\site-packages\llama_cpp\lib'
      'C:\ComfyUI\comfyui_venv_sycl\Lib\site-packages\llama_cpp\bin'
      'C:\ComfyUI\comfyui_venv_sycl\Library\bin'
  )
  $env:PATH = ($llamaDllDirs + $env:PATH) -join [IO.Path]::PathSeparator
  & 'C:\ComfyUI\comfyui_venv_sycl\Scripts\python.exe' -m pytest
  ```

  The suite takes a few seconds. `python -m unittest discover -s tests -t .`
  also works.
- The root `conftest.py` keeps pytest from importing the repository root as a
  package, because its `__init__.py` uses relative imports. Keep it.
- Never open, print or copy `api_key.txt`. It holds the user's real key.

## Before Committing and Pushing

[jev-lint](https://github.com/mizchi/jev-lint) sends a change and `AGENTS.md`
to TypeSafe's Jev model and reports where the change breaks a rule. The rules it
runs are chosen in `.jev-lint.yaml`. It needs `TYPESAFE_API_KEY` in the
environment and Node 24; never print the key or write it to a file.

- After `git add` and before `git commit`, run
  `npx -y jev-lint@0.10.0 commits --staged`. It checks the staged change
  against `AGENTS.md`.
- Before `git push`, run `npx -y jev-lint@0.10.0 commits`. It checks every
  unpushed commit, including whether each message describes its diff.
- Check each finding. Fix it when it is right; it can be wrong, so do not change
  code only because of a finding. Report findings you did not act on.
- Verdicts are cached in `.jev-lint/`, which Git ignores.

## Manual Validation

pytest covers the helper modules and routing, not the nodes running in ComfyUI.
When a change affects the following, say which of these a human should check:

- local GGUF loading, mmproj pairing, and model unloading for the affected
  Qwen family;
- cloud API calls for the affected node and model, which need a real API key;
- the model and mmproj dropdown filtering done by `web/mmproj_filter.js`;
- cancelling a running local generation from ComfyUI.

Never say manual validation was done unless the user did it.

## Reporting

At the end of a code change, report what changed, the tests run, the
documentation updated or why none was needed, the manual checks above that
apply, remaining risks, and one recommended commit message following
`AGENTS.md`.
