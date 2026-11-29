# magnitude chat smoke: load via file-redirected logs (no pipe deadlock),
# poll the log for the serving line, then curl the chat with timings.
$ErrorActionPreference = "Continue"
$model = "C:\Work\gguf\Qwen3.5-4B-Instruct-Q4_K_M.gguf"
$name = [System.IO.Path]::GetFileNameWithoutExtension($model)
$out = "$env:TEMP\magnitude.log"
Remove-Item $out -ErrorAction SilentlyContinue
$p = Start-Process -PassThru -FilePath "C:\Work\magnitude\inference\target\release\magnitude-engine.exe" `
    -ArgumentList "--model", "`"$model`"", "--device", "vulkan", "--port", "8247", `
                  "--host", "127.0.0.1", "--context-tokens", "4096" `
    -RedirectStandardOutput $out -RedirectStandardError "$env:TEMP\magnitude.err"
$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Seconds 15
    if ((Test-Path $out) -or (Test-Path "$env:TEMP\magnitude.err")) {
        $txt = ""
        if (Test-Path $out) { $txt += Get-Content $out -Raw }
        if (Test-Path "$env:TEMP\magnitude.err") { $txt += Get-Content "$env:TEMP\magnitude.err" -Raw }
        if ($txt -match "serving http") { $ready = $true; Write-Output "READY after $((($i+1)*15))s"; break }
        if ($txt -match "internal load failure|error:") { Write-Output "LOAD ERROR:"; $txt | Select-Object -Last 5; break }
    }
}
if ($ready) {
    $payload = @{
        model = $name
        messages = @(@{ role = "user"; content = "Count slowly from 1 to 40." })
        max_tokens = 64
        temperature = 0
        stream = $false
    }
    $body = $payload | ConvertTo-Json -Depth 5 -Compress
    Set-Content -Path "$env:TEMP\magnitude_chat.json" -Value $body -Encoding ASCII -NoNewline
    curl.exe -s -m 600 -X POST "http://127.0.0.1:8247/v1/chat/completions" -H "Content-Type: application/json" -d "@$env:TEMP\magnitude_chat.json"
    Write-Output ""
    Write-Output "ws_mb=$([math]::Round($p.WorkingSet64/1MB))"
}
$p.Kill()