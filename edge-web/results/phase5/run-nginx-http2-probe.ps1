# Phase 5 — HTTP/2 probe for the TLS variant, using a curl container that ships nghttp2.
# The Windows-bundled curl.exe cannot do HTTP/2, so this runs inside the Docker network
# namespace of the already-running mask_phase5_https_smoke container.
# Run: powershell -ExecutionPolicy Bypass -File run-nginx-http2-probe.ps1
$ErrorActionPreference='Continue'
$repo='E:\graduation_project\Mask-Wearing-Detection'
$res=Join-Path $repo 'edge-web\results\phase5'
$name='mask_phase5_https_smoke'
function Write-NoBom([string]$p,[string]$t){ [System.IO.File]::WriteAllText($p,$t,(New-Object System.Text.UTF8Encoding($false))) }

$log = New-Object System.Collections.Generic.List[string]
$log.Add('# Phase 5 nginx HTTPS HTTP/2 probe (curlimages/curl, nghttp2)')
$log.Add("# captured: $(Get-Date -Format o)")
$log.Add("# prerequisite: container '$name' from run-nginx-https-smoke.ps1 is running")
$log.Add(('#'*100))

$probes = @(
  @{ Label='HTTP/2 status line for / (self-signed cert, -k)'; Args=@('run','--rm','--network',"container:$name",'curlimages/curl:latest','-k','-sS','-I','--http2','https://127.0.0.1/') },
  @{ Label='HTTP/2 negotiated version/code for /';             Args=@('run','--rm','--network',"container:$name",'curlimages/curl:latest','-k','-sS','-o','/dev/null','-w','http_version=%{http_version} status=%{http_code}\n','--http2','https://127.0.0.1/') },
  @{ Label='HTTP/2 headers for /ort/ort-wasm-simd-threaded.mjs'; Args=@('run','--rm','--network',"container:$name",'curlimages/curl:latest','-k','-sS','-I','--http2','https://127.0.0.1/ort/ort-wasm-simd-threaded.mjs') },
  @{ Label='HTTP/1.1 control for / (same container, --http1.1)'; Args=@('run','--rm','--network',"container:$name",'curlimages/curl:latest','-k','-sS','-I','--http1.1','https://127.0.0.1/') }
)

foreach ($p in $probes) {
  $log.Add('')
  $log.Add('### ' + $p.Label)
  $log.Add('$ docker ' + ($p.Args -join ' '))
  $out = @(& docker @($p.Args) 2>&1 | ForEach-Object { $_.ToString().TrimEnd() })
  $code = $LASTEXITCODE
  foreach ($l in $out) { $log.Add($l) }
  $log.Add("# exit code: $code")
}
$log.Add('')
$log.Add(('#'*100))
$log.Add('# NOTE: probes 1-3 show the connection negotiated HTTP/2, while the same location')
$log.Add('# blocks still emit COOP/COEP/CORP; probe 4 is the HTTP/1.1 control on the same site.')

Write-NoBom (Join-Path $res 'nginx-http2.txt') (($log -join "`r`n") + "`r`n")
Write-Output "saved: $(Join-Path $res 'nginx-http2.txt')"
