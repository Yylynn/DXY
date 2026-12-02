param([switch]$NoOpen)
$ErrorActionPreference = 'Stop'
$pandoc = (Get-Command pandoc -ErrorAction SilentlyContinue).Source
if (!$pandoc) {
    $pandoc = Get-ChildItem "$env:TEMP/dxy_pdf_tools/pypandoc" -Filter pandoc.exe -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (!$pandoc) { throw 'Install Pandoc (winget install JohnMacFarlane.Pandoc), then reopen the terminal.' }
$report = Join-Path $PSScriptRoot 'DXY_V4_Final.md'
$preview = Join-Path $PSScriptRoot 'DXY_V4_Print.html'
& $pandoc $report --from=markdown --to=html5 --mathml --wrap=none -o $preview
if ($LASTEXITCODE) { throw 'Pandoc export failed.' }
$body = [IO.File]::ReadAllText($preview)
$head = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>DXY V4</title><link rel="stylesheet" href="print.css"><body>'
[IO.File]::WriteAllText($preview, $head + $body + '</body></html>')
if (!$NoOpen) { Start-Process -FilePath $preview }
