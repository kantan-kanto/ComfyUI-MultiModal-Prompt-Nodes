<#
.SYNOPSIS
Runs fermut mutation testing on the helper modules, in a clone of the committed
code.

.DESCRIPTION
fermut copies the project it tests. Run in the repository, it could copy
untracked files such as api_key.txt. This script runs it in a clone of the
committed code instead, which never holds untracked files. Commit a change
before testing it: uncommitted changes are not in the clone.

The repository root is a ComfyUI package whose __init__.py imports the node
modules, and they import ComfyUI modules. In fermut's copy, pytest imports that
package before any conftest.py runs, so the script puts stand-ins for the
ComfyUI modules on PYTHONPATH. torch, dashscope, numpy, PIL and llama_cpp come
from the virtual environment of -Python; the script puts the llama_cpp DLL
directories of that environment on PATH.

Only the helper modules are tested. See docs/mutation-testing.md for why, when
to run which mode, and how to sort the survivors.

.PARAMETER Mode
Diff: the lines changed since -Base. Runs only when a helper module changed.
Full: every line of each helper module, one module at a time.

.PARAMETER Base
The commit that Diff mode compares with. Defaults to the upstream branch, so
it tests the commits not pushed yet.

.EXAMPLE
pwsh tools/run-mutation.ps1 -Python C:\venv\Scripts\python.exe -Fermut C:\venv\Scripts\fermut.exe
#>
[CmdletBinding()]
param(
    [ValidateSet('Diff', 'Full')]
    [string]$Mode = 'Diff',
    [string]$Base = '@{upstream}',
    [string]$Python = 'python',
    [string]$Fermut = 'fermut',
    [string]$WorkRoot = (Join-Path ([IO.Path]::GetTempPath()) 'multimodal-mutation')
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$helperModules = @(
    'api_key_utils.py'
    'api_retry_utils.py'
    'local_gguf_utils.py'
    'prompt_language_utils.py'
    'qwen_api_models.py'
    'qwen_api_utils.py'
)

function Invoke-Git {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "git $($args -join ' ') failed" }
}

if (Invoke-Git -C $repo status --porcelain --untracked-files=no) {
    Write-Warning 'Uncommitted changes are not tested. Commit them first.'
}
$head = Invoke-Git -C $repo rev-parse HEAD
$baseCommit = $null
if ($Mode -eq 'Diff') {
    $baseCommit = Invoke-Git -C $repo rev-parse "$Base^{commit}"
    $changed = @(Invoke-Git -C $repo diff --name-only $baseCommit $head -- @helperModules)
    if ($changed.Count -eq 0) {
        Write-Host "No helper module changed since $baseCommit; nothing to test."
        exit 0
    }
    Write-Host "Changed helper modules: $($changed -join ', ')"
}

# The clone is reused between runs so that fermut can reuse its result cache.
$clone = Join-Path $WorkRoot 'clone'
if (-not (Test-Path (Join-Path $clone '.git'))) {
    New-Item -ItemType Directory -Force $clone | Out-Null
    Invoke-Git -C $clone init --quiet
}
Invoke-Git -C $clone fetch --quiet --no-tags $repo `
    '+refs/heads/*:refs/remotes/source/*' '+refs/remotes/*:refs/remotes/source-remotes/*'
Invoke-Git -C $clone checkout --quiet --force --detach $head

if (Test-Path (Join-Path $clone 'api_key.txt')) {
    throw "api_key.txt is in $clone. It must never be committed; remove it from the commit first."
}

$stubs = Join-Path $WorkRoot 'stubs'
$stubFiles = @{
    'comfy/__init__.py'            = ''
    'comfy/utils.py'               = ''
    'node_helpers.py'              = ''
    'comfy_execution/__init__.py'  = ''
    'comfy_execution/graph.py'     = "class ExecutionBlocker:`n    def __init__(self, message=None):`n        self.message = message`n"
    'folder_paths.py'              = "models_dir = `"`"`n`n`ndef get_folder_paths(_key):`n    return []`n"
}
foreach ($entry in $stubFiles.GetEnumerator()) {
    $path = Join-Path $stubs $entry.Key
    New-Item -ItemType Directory -Force (Split-Path $path -Parent) | Out-Null
    [IO.File]::WriteAllText($path, $entry.Value)
}

# llama_cpp loads its DLLs from PATH on Windows.
$venv = Split-Path (Split-Path (Get-Command $Python).Source -Parent) -Parent
$llamaDllDirs = @(
    (Join-Path $venv 'Lib\site-packages\llama_cpp\lib')
    (Join-Path $venv 'Lib\site-packages\llama_cpp\bin')
    (Join-Path $venv 'Library\bin')
) | Where-Object { Test-Path $_ }

$runs = if ($Mode -eq 'Diff') {
    , @{ Name = 'diff'; Args = @('run', '.', '--diff-only', $baseCommit) }
} else {
    $helperModules | ForEach-Object {
        @{ Name = "full-$([IO.Path]::GetFileNameWithoutExtension($_))"; Args = @('run', $_) }
    }
}

$savedPythonPath = $env:PYTHONPATH
$savedPath = $env:PATH
$env:PYTHONPATH = $stubs
$env:PATH = (@($llamaDllDirs) + $env:PATH) -join [IO.Path]::PathSeparator
$exitCode = 0
$reports = @()
Push-Location $clone
try {
    Write-Host "Testing $head in $clone ($Mode$(if ($baseCommit) { " since $baseCommit" }))"
    foreach ($run in $runs) {
        $report = Join-Path $WorkRoot "report-$($run.Name).json"
        & $Fermut @($run.Args + @('--tests', 'tests', '--python', $Python, '--json', $report))
        if ($LASTEXITCODE -ne 0) { $exitCode = $LASTEXITCODE }
        $reports += $report
    }
} finally {
    Pop-Location
    $env:PYTHONPATH = $savedPythonPath
    $env:PATH = $savedPath
}

# fermut has no option to leave a file out, so Diff mode also mutates the
# changed lines of node modules, tests and conftest.py. Only the helper modules
# are in scope; leave the rest out of the summary.
foreach ($report in $reports) {
    if (-not (Test-Path $report)) { continue }
    Write-Host "Report: $report"
    (Get-Content $report -Raw | ConvertFrom-Json).outcomes |
        Where-Object { $_.status -in 'killed', 'survived' } |
        Group-Object { Split-Path $_.mutant.file -Leaf } |
        Where-Object Name -in $helperModules |
        ForEach-Object {
            $survived = @($_.Group | Where-Object status -eq 'survived').Count
            Write-Host ("{0}: {1} survived, {2} killed" -f $_.Name, $survived, ($_.Count - $survived))
        }
}
exit $exitCode
