# Repeatedly extract newly downloaded zip members and compute their features until all 686 records are done.
$code = $PSScriptRoot
$py = "$env:USERPROFILE\venvs\chbmit\Scripts\python.exe"
Set-Location $code
# one BLAS/OpenMP thread per worker process to avoid oversubscription
$env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
for ($i = 0; $i -lt 400; $i++) {
    & $py unzip_partial.py --parts ..\data\zenodo --out ..\data\bids
    & $py extract_features.py --raw ..\data\bids\BIDS_CHB-MIT --out ..\data\features --jobs 4
    $n = (Get-ChildItem ..\data\features -Recurse -Filter *.npz | Where-Object { $_.Name -notlike "*.tmp.npz" }).Count
    $ex = if (Test-Path ..\data\features\extraction_log.csv) { (Select-String -Path ..\data\features\extraction_log.csv -Pattern "excluded|error").Count } else { 0 }
    "$(Get-Date -Format HH:mm) features: $n, excluded: $ex"
    if ($n + $ex -ge 686) { break }
    Start-Sleep 60
}
