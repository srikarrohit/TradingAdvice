# Runs on laptop login (registered via Task Scheduler): re-backtests, retrains
# the ML ensemble, and pushes the trained model to EC2 for the daily cron job
# to pick up. Laptop pushes to EC2 (not the other way around) since EC2 has a
# static IP and the laptop doesn't -- see README for why.
#
# Deliberately NOT setting $ErrorActionPreference = "Stop": Python's logging
# module writes to stderr by default, and with 2>&1 merging, PowerShell 5.1
# wraps every merged stderr line as a terminating NativeCommandError under
# "Stop" -- so the very first log line python/backtest.py emits would abort
# the whole script. Exit codes are checked explicitly via $LASTEXITCODE
# after each call instead, which is the correct way to detect real failures.
$Root = "C:\Users\Srikar\OneDrive\Documents\Trade Market"
Set-Location $Root

$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir ("train_sync_{0}.log" -f (Get-Date -Format "yyyy-MM-dd_HHmmss"))

function Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Output $line
    Add-Content -Path $LogFile -Value $line
}

try {
    Log "=== Starting backtest + ML training ==="
    & "$Root\venv\Scripts\python.exe" -m backtest.backtest 2>&1 | Tee-Object -Append -FilePath $LogFile
    if ($LASTEXITCODE -ne 0) { throw "backtest.py failed with exit code $LASTEXITCODE" }

    & "$Root\venv\Scripts\python.exe" -m backtest.train_model 2>&1 | Tee-Object -Append -FilePath $LogFile
    if ($LASTEXITCODE -ne 0) { throw "train_model.py failed with exit code $LASTEXITCODE" }

    Log "=== Training complete, pushing model to EC2 ==="
    $ModelFile = Join-Path $Root "data_cache\ml_model.joblib"
    if (-not (Test-Path $ModelFile)) { throw "Trained model not found at $ModelFile" }

    & scp -i "$Root\TradingServer.pem" -o StrictHostKeyChecking=accept-new `
        $ModelFile "ec2-user@18.61.57.195:~/trade-market/data_cache/ml_model.joblib" 2>&1 | Tee-Object -Append -FilePath $LogFile
    if ($LASTEXITCODE -ne 0) { throw "scp to EC2 failed with exit code $LASTEXITCODE" }

    $HistoryFile = Join-Path $Root "data_cache\ml_training_history.csv"
    if (Test-Path $HistoryFile) {
        & scp -i "$Root\TradingServer.pem" -o StrictHostKeyChecking=accept-new `
            $HistoryFile "ec2-user@18.61.57.195:~/trade-market/data_cache/ml_training_history.csv" 2>&1 | Tee-Object -Append -FilePath $LogFile
    }

    Log "=== Done: EC2 now has the freshly trained model ==="
}
catch {
    Log "ERROR: $_"
    exit 1
}
