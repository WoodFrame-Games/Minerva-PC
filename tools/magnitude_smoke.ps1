# smoke magnitude-engine on a GGUF and capture its stderr
$ErrorActionPreference = "Continue"
$psi = [System.Diagnostics.ProcessStartInfo]::new()
$psi.FileName = "C:\Work\magnitude\inference\target\release\magnitude-engine.exe"
$psi.RedirectStandardError = $true
$psi.RedirectStandardOutput = $true
$psi.UseShellExecute = $false
$args = @("--model", "C:\Work\gguf\Qwen3.5-4B-Instruct-Q4_K_M.gguf",
          "--device", "auto", "--port", "8234", "--host", "127.0.0.1",
          "--context-tokens", "4096", "--tuning-budget", "0")
$psi.Arguments = (($args | ForEach-Object { if ($_ -match '\s') { '"' + ($_ -replace '"','""') + '"' } else { $_ } }) -join ' ')
$p = [System.Diagnostics.Process]::Start($psi)
Start-Sleep -Seconds 25
if ($p.HasExited) {
    $log = $p.StandardError.ReadToEnd() + $p.StandardOutput.ReadToEnd()
    Write-Output "EXITED rc=$($p.ExitCode)"
    Write-Output $log
} else {
    Write-Output "still running pid=$($p.Id)"
    $p.Kill()
}