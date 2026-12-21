# Full experimental campaign: 5 experiments x 30 seeds (seeds 0-29), then the figures.
# Every step can be stopped and restarted: seeds that are done are skipped.
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File experiments\run_campaign.ps1
# Total time on an RTX 2060: about 22 hours.

# Not "Stop": Windows PowerShell would treat any line Python prints on stderr (warnings) as fatal.
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$py = ".venv\Scripts\python.exe"
$seeds = 0..29

# tag, extra arguments (each experiment keeps the settings of its first 10 seeds)
$experiments = @(
    @("size",    @("--fitness", "logloss", "--size-penalty", "0.01")),
    @("size64",  @("--fitness", "logloss", "--size-penalty", "0.01", "--size", "64")),
    @("",        @()),
    @("logloss", @("--fitness", "logloss")),
    @("cv",      @("--fitness", "logloss", "--cv-folds", "3"))
)

foreach ($e in $experiments) {
    $tag, $extra = $e[0], $e[1]
    $folder = if ($tag) { "results_$tag" } else { "results" }
    New-Item -ItemType Directory -Force $folder | Out-Null
    $tagArgs = if ($tag) { @("--tag", $tag) } else { @() }
    Write-Host "=== experiment '$folder' started $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
    & $py experiments\run_all.py --seeds @seeds @extra @tagArgs 2>&1 | ForEach-Object { $_; Add-Content -Encoding UTF8 -Path "$folder\run_log.txt" -Value "$_" }
    if ($LASTEXITCODE -ne 0) { throw "run_all.py failed for '$folder'" }
    & $py experiments\make_figures.py @tagArgs
}
Write-Host "=== campaign finished $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
