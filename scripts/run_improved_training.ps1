# Improved RL Training Run
# Writes to results/gpu_rl_improved and models/gpu_rl_improved

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "=== Starting improved GPU RL training ===" -ForegroundColor Cyan
Write-Host "Episodes:          400"
Write-Host "Episodes/update:   8"
Write-Host "Train epochs:      10"
Write-Host "Reward scale:      100"
Write-Host "Learning rate:     1e-4 (cosine decay)"
Write-Host "Policy layers:     3"
Write-Host "Eval seeds:        5"
Write-Host ""

Push-Location $Root
try {
    python -u gpu_rl\train.py `
        --episodes 400 `
        --episodes-per-update 8 `
        --train-epochs 10 `
        --reward-scale 100 `
        --lr 1e-4 `
        --policy-layers 3 `
        --eval-interval 20 `
        --eval-seeds 10001 10002 10003 10004 10005 `
        --model-dir models/gpu_rl_improved `
        --result-dir results/gpu_rl_improved

    if ($LASTEXITCODE -ne 0) {
        Write-Host "Training failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }

    Write-Host ""
    Write-Host "=== Generating report plots ===" -ForegroundColor Cyan
    python scripts\plot_rl_report.py `
        --metrics results/gpu_rl_improved/training_metrics.csv `
        --out     results/gpu_rl_improved/report_plots

    Write-Host ""
    Write-Host "=== Done! Plots are in results/gpu_rl_improved/report_plots/ ===" -ForegroundColor Green
} finally {
    Pop-Location
}
