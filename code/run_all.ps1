# Run all configurations in 4 parallel processes (separate output folders, merged afterwards).
$code = $PSScriptRoot
$py = "$env:USERPROFILE\venvs\chbmit\Scripts\python.exe"
$groups = @{
  "a" = @("MORSE", "SP", "SP+align", "MORSE-noctx", "MORSE-noMTS", "MORSE-noBP", "MTS only", "MORSE-alignall")
  "b" = @("BP", "CONV+BP", "BP+align", "CONV+BP+align", "MORSE-noalign", "MORSE-noMOP", "MOP only", "MORSE+CONV")
  "c" = @("OP-fixed", "OP-fixed+align", "MSPE", "MSPE+align", "MORSE-chan", "MORSE-MOP>MSPE")
  "d" = @("BP+align+pool", "CONV+BP+align+pool", "SP+align+pool", "BP+align+pool+ctx", "CONV+BP+align+pool+ctx")
}
$jobs = foreach ($k in $groups.Keys) {
  Start-Job -ArgumentList $code, $py, $k, $groups[$k] -ScriptBlock {
    param($code, $py, $k, $names)
    $env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
    Set-Location $code
    & $py -u run_experiments.py --asm ..\data\assembled --out "..\results\run_$k" --only @names *> "..\results\log_$k.txt"
    if ($k -eq "d") { & $py -u leakage_demo.py --asm ..\data\assembled --out ..\results *> "..\results\log_leakage.txt" }
  }
}
$jobs | Wait-Job | Receive-Job
"all done"
