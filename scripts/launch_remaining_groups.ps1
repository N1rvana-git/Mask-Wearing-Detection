param(
  [string]$Exps = '2,3',      # comma-separated group ids, e.g. '3' or '2,3'
  [int]$Batch = 8,
  [int]$Imgsz = 640,
  [string]$GamAt = 'p4',
  [string]$Device = '0',
  [int]$Epochs = 100,
  [switch]$Run,               # internal: actually run the groups
  [switch]$PrintPlan         # only print what would run, then exit
)
# Launch Track A groups one after another (never in parallel).
# Default (no -Run): spawn a detached hidden pwsh that runs this script with
# -Run, write its PID to logs\runner.pid, and return immediately.
# -Run: run the groups sequentially, stop at the first failure, keep per-group logs.
$ErrorActionPreference = 'Stop'
$root   = 'E:\graduation_project\Mask-Wearing-Detection'
$py     = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'runs\trackA_ablation\logs'
$names  = @{ 0 = 'Exp0_Baseline'; 1 = 'Exp1_WIoU'; 2 = 'Exp2_GAM'; 3 = 'Exp3_GAM_WIoU' }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Parse the group list (single token, so it survives `pwsh -File ... -Exps 2,3`).
$expList = @($Exps -split ',' | ForEach-Object { [int]$_.Trim() })
foreach ($e in $expList) { if (-not $names.ContainsKey($e)) { throw "unknown exp id: $e (use 0..3)" } }

$stamp   = Get-Date -Format 'yyyyMMdd_HHmmss'
$mainLog = Join-Path $logDir ("runner_exp{0}_{1}.log" -f ($expList -join '_'), $stamp)

if ($PrintPlan) {
  "[plan] exps=$($expList -join ',')  batch=$Batch  imgsz=$Imgsz  gam-at=$GamAt  device=$Device  epochs=$Epochs"
  foreach ($e in $expList) {
    "[plan] $($names[$e]): $py scripts/run_trackA_ablations.py --exp $e --execute --epochs $Epochs --batch $Batch --imgsz $Imgsz --gam-at $GamAt --device $Device"
  }
  return
}

if (-not $Run) {
  $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Run',
    '-Exps', ($expList -join ','), '-Batch', "$Batch", '-Imgsz', "$Imgsz", '-GamAt', $GamAt,
    '-Device', $Device, '-Epochs', "$Epochs")
  $p = Start-Process -FilePath 'pwsh' -ArgumentList $argList -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput $mainLog -RedirectStandardError ($mainLog -replace '\.log$', '.err.log') -PassThru
  $p.Id | Out-File -LiteralPath (Join-Path $logDir 'runner.pid') -Encoding ascii
  "[launch] pid=$($p.Id)  exps=$($expList -join ',')  batch=$Batch  imgsz=$Imgsz  gam-at=$GamAt  device=$Device  epochs=$Epochs"
  "[launch] runner log: $mainLog"
  return
}

# ---- child process: the actual sequential run ----
$env:PYTORCH_CUDA_ALLOC_CONF = 'max_split_size_mb:256'
"[run] start $(Get-Date -Format s)  exps=$($expList -join ',')  PYTORCH_CUDA_ALLOC_CONF=$($env:PYTORCH_CUDA_ALLOC_CONF)"
foreach ($e in $expList) {
  $name = $names[$e]
  $csv  = Join-Path $root "runs\trackA_ablation\$name\results.csv"
  $done = (Test-Path -LiteralPath $csv) -and ((Import-Csv -LiteralPath $csv | Measure-Object).Count -ge $Epochs) -and
          (Test-Path -LiteralPath (Join-Path $root "runs\trackA_ablation\$name\weights\best.pt"))
  if ($done) { "[run] $(Get-Date -Format s)  $name already complete ($Epochs rows) -> skip"; continue }
  $out  = Join-Path $logDir "$name.log"
  $err  = Join-Path $logDir "$name.err.log"
  $argList = @('scripts/run_trackA_ablations.py', '--exp', "$e", '--execute', '--epochs', "$Epochs",
    '--batch', "$Batch", '--imgsz', "$Imgsz", '--gam-at', $GamAt, '--device', $Device)
  "[run] $(Get-Date -Format s)  starting $name  -> $out"
  $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $root -NoNewWindow -Wait `
    -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
  $rc = $p.ExitCode
  $rows = if (Test-Path -LiteralPath $csv) { (Import-Csv -LiteralPath $csv | Measure-Object).Count } else { 0 }
  "[run] $(Get-Date -Format s)  $name exited rc=$rc  results.csv rows=$rows/$Epochs"
  if ($rc -ne 0 -or $rows -lt $Epochs) {
    "[run] STOP: $name did not finish (rc=$rc, rows=$rows/$Epochs). Remaining groups not started."
    "----- tail of $err -----"
    Get-Content -LiteralPath $err -Tail 40
    exit 1
  }
}
"[run] all requested groups finished: $($expList -join ',')"
