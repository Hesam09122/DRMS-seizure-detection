# Download the BIDS version of CHB-MIT (Dan et al., Zenodo record 10259996; 18 double-banana
# channels, chb21 stored as sub-01/ses-02) in 4 resumable byte ranges, then join and verify md5.
# Used because the PhysioNet/AWS route was unreachable from this machine.
param([string]$Dest = "$PSScriptRoot\..\data\zenodo")
$url = "https://zenodo.org/api/records/10259996/files/BIDS_CHB-MIT.zip/content"
$size = 21686911024
New-Item -ItemType Directory -Force $Dest | Out-Null
$n = 4; $chunk = [math]::Ceiling($size / $n)
$jobs = for ($i = 0; $i -lt $n; $i++) {
    $a = $i * $chunk; $b = [math]::Min($size, ($i + 1) * $chunk) - 1
    $part = Join-Path $Dest "part$i"
    Start-Job -ArgumentList $url, $a, $b, $part -ScriptBlock {
        param($url, $a, $b, $part)
        $want = $b - $a + 1
        for ($try = 0; $try -lt 500; $try++) {
            $have = if (Test-Path $part) { (Get-Item $part).Length } else { 0 }
            if ($have -ge $want) { break }
            curl.exe -s -S -L --retry 5 --connect-timeout 30 --speed-limit 20000 --speed-time 60 -r "$($a + $have)-$b" $url -o "$part.cur"
            if (Test-Path "$part.cur") {
                $fs = [IO.File]::Open($part, 'Append'); $src = [IO.File]::OpenRead("$part.cur")
                $src.CopyTo($fs); $src.Close(); $fs.Close(); Remove-Item "$part.cur"
            }
            Start-Sleep 5
        }
        "$part " + (Get-Item $part).Length + " / $want"
    }
}
$jobs | Wait-Job | Receive-Job
$out = Join-Path $Dest "BIDS_CHB-MIT.zip"
$fs = [IO.File]::Create($out)
for ($i = 0; $i -lt $n; $i++) { $src = [IO.File]::OpenRead((Join-Path $Dest "part$i")); $src.CopyTo($fs); $src.Close() }
$fs.Close()
"joined: " + (Get-Item $out).Length + " bytes (expected $size)"
(Get-FileHash -Algorithm MD5 $out).Hash
