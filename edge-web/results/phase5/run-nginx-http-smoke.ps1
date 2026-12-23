# Phase 5 — reproducible HTTP header smoke for deployment/nginx/default.conf
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File run-nginx-http-smoke.ps1
# Requires: Docker Desktop daemon + nginx:alpine + this repo at E:\graduation_project\Mask-Wearing-Detection
$ErrorActionPreference='Continue'
$repo='E:\graduation_project\Mask-Wearing-Detection'
$res=Join-Path $repo 'edge-web\results\phase5'
$ng=Join-Path $repo 'deployment\nginx'
$dist=Join-Path $repo 'edge-web\dist'
$edge=Join-Path $repo 'artifacts\edge'
$golden=Join-Path $repo 'artifacts\golden'
$name='mask_phase5_smoke'
$base='http://127.0.0.1:18080'

function Write-NoBom([string]$p,[string]$t){ [System.IO.File]::WriteAllText($p,$t,(New-Object System.Text.UTF8Encoding($false))) }
$log = New-Object System.Collections.Generic.List[string]
function L([string]$s){ $script:log.Add($s) }
function Invoke-Curl([string[]]$curlArgs) {
  $out = @(& curl.exe @curlArgs 2>&1 | ForEach-Object { $_.ToString().TrimEnd() })
  return @{ Out = $out; Code = $LASTEXITCODE }
}
function Hdr([string[]]$h, [string]$n) {
  $line = @($h | Where-Object { $_ -match ('^' + [regex]::Escape($n) + '\s*:') })[0]
  if ($line) { return ([regex]::Match($line, ':\s*(.*)$')).Groups[1].Value.Trim() }
  return $null
}
$fails = New-Object System.Collections.Generic.List[string]
$checks = 0
function Assert([string]$label, [string]$what, $actual, $expected) {
  $script:checks++
  if ("$actual" -eq "$expected") { L ("[ASSERT PASS] {0} :: {1} = {2}" -f $label, $what, $actual) }
  else { L ("[ASSERT FAIL] {0} :: {1} expected [{2}] actual [{3}]" -f $label, $what, $expected, $actual); $script:fails.Add("$label :: $what expected [$expected] actual [$actual]") }
}
function AssertAbsent([string]$label, [string]$what, $actual) {
  $script:checks++
  if ($null -eq $actual -or "$actual" -eq '') { L ("[ASSERT PASS] {0} :: {1} absent" -f $label, $what) }
  else { L ("[ASSERT FAIL] {0} :: {1} should be absent but is [{2}]" -f $label, $what, $actual); $script:fails.Add("$label :: $what should be absent but is [$actual]") }
}

docker rm -f $name 2>$null | Out-Null
$runArgs = @('run','-d','--name',$name,'-p','18080:80','--add-host','backend:127.0.0.1',
  '-v',"$ng\nginx.conf:/etc/nginx/nginx.conf:ro",
  '-v',"$ng\default.conf:/etc/nginx/conf.d/default.conf:ro",
  '-v',"$ng\mime.types:/etc/nginx/mime.types:ro",
  '-v',"${dist}:/usr/share/nginx/html:ro",
  '-v',"${edge}:/usr/share/nginx/html/models:ro",
  '-v',"${golden}:/usr/share/nginx/html/golden:ro",
  'nginx:alpine')
L "# Phase 5 nginx HTTP header smoke"
L "# captured: $(Get-Date -Format o)"
L ("# docker command: docker " + ($runArgs -join ' '))
$cid = (& docker @runArgs 2>&1 | ForEach-Object { $_.ToString().Trim() })
L "# container id: $cid"
L ('#'*100)

$ready=$false; $code='000'
for ($i=0; $i -lt 40; $i++) {
  $code = (& curl.exe -s -o NUL -w "%{http_code}" --max-time 2 "$base/health" 2>$null)
  if ("$code" -eq '200') { $ready=$true; break }
  Start-Sleep -Milliseconds 250
}
L ("# readiness($base/health -> $code): $ready")
if (-not $ready) {
  L "# container logs:"; (& docker logs $name 2>&1) | ForEach-Object { L $_.ToString().TrimEnd() }
  Write-NoBom (Join-Path $res 'nginx-headers.txt') (($log -join "`r`n") + "`r`n")
  throw 'nginx smoke container did not become ready'
}

function Head([string]$label, [string]$path, [string[]]$extra = @()) {
  $a = @('-sS','-I') + $extra + @($base + $path)
  L ""; L "### $label"; L ("$ curl.exe " + ($a -join ' '))
  $r = Invoke-Curl $a
  foreach ($l in $r.Out) { L $l }
  L "# curl exit: $($r.Code)"
  return $r.Out
}

# Iso=$true  -> COOP/COEP/CORP must be present (static document/resources)
# Iso=$false -> isolation headers must be absent (/api/, /ws/, fallback 404)
$specs = @(
  @{ P='/';                                   Code=200; CT='text/html';                CC='no-cache';                            Iso=$true;  Label='index via / (rewrite -> /index.html)' },
  @{ P='/index.html';                         Code=200; CT='text/html';                CC='no-cache';                            Iso=$true;  Label='index.html' },
  @{ P='/harness.html';                       Code=200; CT='text/html';                CC='no-cache';                            Iso=$true;  Label='harness.html' },
  @{ P='/assets/index-Dlk659-2.js';           Code=200; CT='application/javascript';   CC='public, max-age=31536000, immutable'; Iso=$true;  Label='hashed entry JS' },
  @{ P='/assets/main-C9WOsjwt.js';            Code=200; CT='application/javascript';   CC='public, max-age=31536000, immutable'; Iso=$true;  Label='hashed app JS' },
  @{ P='/assets/inference.worker-DCmMSAlY.js';Code=200; CT='application/javascript';   CC='public, max-age=31536000, immutable'; Iso=$true;  Label='hashed worker JS (ES module)' },
  @{ P='/assets/index-CXNx_Lns.css';          Code=200; CT='text/css';                 CC='public, max-age=31536000, immutable'; Iso=$true;  Label='hashed CSS' },
  @{ P='/ort/ort-wasm-simd-threaded.mjs';     Code=200; CT='text/javascript';          CC='public, max-age=2592000';             Iso=$true;  Label='ORT loader .mjs' },
  @{ P='/ort/ort-wasm-simd-threaded.wasm';    Code=200; CT='application/wasm';         CC='public, max-age=2592000';             Iso=$true;  Label='ORT threaded .wasm' },
  @{ P='/ort/ort-wasm-simd-threaded.asyncify.mjs'; Code=200; CT='text/javascript';     CC='public, max-age=2592000';             Iso=$true;  Label='ORT asyncify .mjs' },
  @{ P='/ort/ort.webgpu.min.mjs';             Code=200; CT='text/javascript';          CC='public, max-age=2592000';             Iso=$true;  Label='ORT webgpu .mjs' },
  @{ P='/models/yolo11n_mask_fp16.onnx';      Code=200; CT='application/octet-stream'; CC='public, max-age=2592000';             Iso=$true;  Label='ONNX fp16' },
  @{ P='/golden/expected.json';               Code=200; CT='application/json';         CC='no-store';                            Iso=$true;  Label='golden expected.json' },
  @{ P='/golden/sample.jpg';                  Code=200; CT='image/jpeg';               CC='no-store';                            Iso=$true;  Label='golden sample.jpg' },
  @{ P='/health';                             Code=200; CT='text/plain';               CC=$null;                                 Iso=$false; Label='nginx liveness' },
  @{ P='/api/health';                         Code=502; CT=$null;                      CC=$null;                                 Iso=$false; Label='API proxy (backend down -> 502)' },
  @{ P='/api/model/info';                     Code=502; CT=$null;                      CC=$null;                                 Iso=$false; Label='API proxy (backend down -> 502)' },
  @{ P='/ws';                                 Code=502; CT=$null;                      CC=$null;                                 Iso=$false; Label='WS proxy path (backend down -> 502)' },
  @{ P='/does-not-exist';                     Code=404; CT=$null;                      CC=$null;                                 Iso=$false; Label='unknown path -> 404 (no SPA fallback)' },
  @{ P='/assets/does-not-exist.js';           Code=404; CT=$null;                      CC=$null;                                 Iso=$true;  Label='missing hashed asset -> 404 (static location keeps isolation headers)' },
  @{ P='/.git/config';                        Code=403; CT=$null;                      CC=$null;                                 Iso=$false; Label='dotfile deny' }
)

foreach ($s in $specs) {
  $h = Head $s.Label $s.P
  $status = if ($h.Count -gt 0) { [int]([regex]::Match($h[0], '^HTTP/\S+\s+(\d+)').Groups[1].Value) } else { -1 }
  Assert $s.Label 'status' $status $s.Code
  if ($s.CT) { Assert $s.Label 'Content-Type' (Hdr $h 'Content-Type') $s.CT }
  if ($s.CC) { Assert $s.Label 'Cache-Control' (Hdr $h 'Cache-Control') $s.CC }
  if ($s.Iso) {
    Assert $s.Label 'COOP' (Hdr $h 'Cross-Origin-Opener-Policy') 'same-origin'
    Assert $s.Label 'COEP' (Hdr $h 'Cross-Origin-Embedder-Policy') 'require-corp'
    Assert $s.Label 'CORP' (Hdr $h 'Cross-Origin-Resource-Policy') 'same-origin'
  } else {
    AssertAbsent $s.Label 'COOP' (Hdr $h 'Cross-Origin-Opener-Policy')
    AssertAbsent $s.Label 'COEP' (Hdr $h 'Cross-Origin-Embedder-Policy')
    AssertAbsent $s.Label 'CORP' (Hdr $h 'Cross-Origin-Resource-Policy')
  }
}

foreach ($p in @('/assets/main-C9WOsjwt.js','/ort/ort-wasm-simd-threaded.wasm','/index.html')) {
  $a = @('-sS','-D','-','-o','NUL','-H','Accept-Encoding: gzip',($base + $p))
  L ""; L "### gzip probe $p"; L ("$ curl.exe " + ($a -join ' '))
  $r = Invoke-Curl $a
  foreach ($l in $r.Out) { L $l }
  L "# curl exit: $($r.Code)"
  Assert "gzip $p" 'Content-Encoding' (Hdr $r.Out 'Content-Encoding') 'gzip'
}

L ""; L "### WebSocket upgrade forwarding probe (backend:5000 -> busybox nc inside the same container)"
& docker exec -d $name sh -c 'sleep 6 | nc -l -p 5000 > /tmp/ws_req.txt 2>/tmp/ws_err.txt &' 2>&1 | ForEach-Object { L $_.ToString() }
Start-Sleep -Milliseconds 600
$a = @('-sS','-o','NUL','-D','-','--max-time','3','--http1.1',
  '-H','Connection: Upgrade','-H','Upgrade: websocket',
  '-H','Sec-WebSocket-Version: 13','-H','Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==',
  ($base + '/ws'))
L ("$ curl.exe " + ($a -join ' '))
$r = Invoke-Curl $a
foreach ($l in $r.Out) { L $l }
L "# curl exit: $($r.Code) (28 = timed out waiting for a handshake from nc; expected)"
Start-Sleep -Milliseconds 900
L "# request bytes received by the fake backend (nc):"
$ws = @(& docker exec $name sh -c 'cat /tmp/ws_req.txt 2>/dev/null' 2>&1 | ForEach-Object { $_.ToString().TrimEnd() })
foreach ($l in $ws) { L $l }
$wsText = ($ws -join "`n")
Assert 'WS probe' 'request line GET /ws' ([bool]($wsText -match '^GET /ws HTTP/1\.1')) $true
Assert 'WS probe' 'Connection: upgrade forwarded' ([bool]($wsText -match '(?im)^Connection:\s*upgrade\s*$')) $true
Assert 'WS probe' 'Upgrade: websocket forwarded' ([bool]($wsText -match '(?im)^Upgrade:\s*websocket\s*$')) $true
Assert 'WS probe' 'X-Real-IP added' ([bool]($wsText -match '(?im)^X-Real-IP:\s*\S+')) $true
& docker exec $name sh -c 'pkill nc 2>/dev/null; true' 2>&1 | Out-Null

L ""; L ('#'*100); L "# summary: $checks assertions, $($fails.Count) failed"
foreach ($f in $fails) { L "# FAILED: $f" }
L ""; L "# container stdout/stderr:"
(& docker logs $name 2>&1) | ForEach-Object { L $_.ToString().TrimEnd() }

Write-NoBom (Join-Path $res 'nginx-headers.txt') (($log -join "`r`n") + "`r`n")
Write-Output "saved: $(Join-Path $res 'nginx-headers.txt')"
Write-Output "checks=$checks failures=$($fails.Count)"
$fails | ForEach-Object { Write-Output "FAIL: $_" }
Write-Output "# container '$name' left RUNNING for follow-up captures (nginx -T, TLS smoke); remove with: docker rm -f $name"
