# Phase 5 — reproducible HTTPS header smoke for deployment/nginx/https.conf
# Run: powershell -ExecutionPolicy Bypass -File run-nginx-https-smoke.ps1
$ErrorActionPreference='Continue'
$repo='E:\graduation_project\Mask-Wearing-Detection'
$res=Join-Path $repo 'edge-web\results\phase5'
$ng=Join-Path $repo 'deployment\nginx'
$dist=Join-Path $repo 'edge-web\dist'
$edge=Join-Path $repo 'artifacts\edge'
$golden=Join-Path $repo 'artifacts\golden'
$name='mask_phase5_https_smoke'
$plain='http://127.0.0.1:18081'
$tls='https://127.0.0.1:18443'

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
$runArgs = @('run','-d','--name',$name,'-p','18081:80','-p','18443:443','--add-host','backend:127.0.0.1',
  '-v',"$ng\nginx.conf:/etc/nginx/nginx.conf:ro",
  '-v',"$ng\https.conf:/etc/nginx/conf.d/default.conf:ro",
  '-v',"$ng\mime.types:/etc/nginx/mime.types:ro",
  '-v',"$ng\ssl:/etc/nginx/ssl:ro",
  '-v',"${dist}:/usr/share/nginx/html:ro",
  '-v',"${edge}:/usr/share/nginx/html/models:ro",
  '-v',"${golden}:/usr/share/nginx/html/golden:ro",
  'nginx:alpine')
L "# Phase 5 nginx HTTPS (TLS variant) header smoke"
L "# captured: $(Get-Date -Format o)"
L ("# docker command: docker " + ($runArgs -join ' '))
$cid = (& docker @runArgs 2>&1 | ForEach-Object { $_.ToString().Trim() })
L "# container id: $cid"
L ('#'*100)

$ready=$false; $code='000'
for ($i=0; $i -lt 40; $i++) {
  $code = (& curl.exe -k -s -o NUL -w "%{http_code}" --max-time 2 "$tls/health" 2>$null)
  if ("$code" -eq '200') { $ready=$true; break }
  Start-Sleep -Milliseconds 250
}
L ("# readiness($tls/health -> $code): $ready")
if (-not $ready) {
  L "# container logs:"; (& docker logs $name 2>&1) | ForEach-Object { L $_.ToString().TrimEnd() }
  Write-NoBom (Join-Path $res 'nginx-headers-https.txt') (($log -join "`r`n") + "`r`n")
  throw 'https smoke container did not become ready'
}

function Head([string]$label, [string]$url, [string[]]$extra = @()) {
  $a = @('-sS','-I') + $extra + @($url)
  L ""; L "### $label"; L ("$ curl.exe " + ($a -join ' '))
  $r = Invoke-Curl $a
  foreach ($l in $r.Out) { L $l }
  L "# curl exit: $($r.Code)"
  return $r.Out
}

# --- 80 -> 443 redirect ------------------------------------------------------
$h = Head 'HTTP :80 / -> 301 https' "$plain/"
Assert 'redirect' 'status' ([int]([regex]::Match($h[0], '^HTTP/\S+\s+(\d+)').Groups[1].Value)) 301
# 跳转使用 $host（nginx 会去掉端口），compose 的 80->443 场景是正确的；
# 若把 TLS 监听在非 443 端口，需要改用 $http_host 才能保留端口。
Assert 'redirect' 'Location' (Hdr $h 'Location') 'https://127.0.0.1/'
L '# [NOTE] redirect Location uses $host (port stripped by nginx); correct for the compose 80->443 mapping, use $http_host if TLS listens on a non-443 port.'
$h = Head 'HTTP :80 /health stays local 200' "$plain/health"
Assert 'redirect /health' 'status' ([int]([regex]::Match($h[0], '^HTTP/\S+\s+(\d+)').Groups[1].Value)) 200

# --- TLS site ---------------------------------------------------------------
$specs = @(
  @{ P='/';                                     Label='HTTPS index via /';      Code=200; CT='text/html';                CC='no-cache';                            Iso=$true;  Hsts=$true },
  @{ P='/harness.html';                         Label='HTTPS harness.html';     Code=200; CT='text/html';                CC='no-cache';                            Iso=$true;  Hsts=$true },
  @{ P='/assets/main-C9WOsjwt.js';              Label='HTTPS hashed JS';        Code=200; CT='application/javascript';   CC='public, max-age=31536000, immutable'; Iso=$true;  Hsts=$true },
  @{ P='/ort/ort-wasm-simd-threaded.mjs';       Label='HTTPS ORT .mjs';         Code=200; CT='text/javascript';          CC='public, max-age=2592000';             Iso=$true;  Hsts=$true },
  @{ P='/ort/ort-wasm-simd-threaded.wasm';      Label='HTTPS ORT .wasm';        Code=200; CT='application/wasm';         CC='public, max-age=2592000';             Iso=$true;  Hsts=$true },
  @{ P='/models/yolo11n_mask_fp16.onnx';        Label='HTTPS ONNX';             Code=200; CT='application/octet-stream'; CC='public, max-age=2592000';             Iso=$true;  Hsts=$true },
  @{ P='/golden/expected.json';                 Label='HTTPS golden json';      Code=200; CT='application/json';         CC='no-store';                            Iso=$true;  Hsts=$true },
  @{ P='/api/health';                           Label='HTTPS API proxy (502)';  Code=502; CT=$null;                      CC=$null;                                 Iso=$false; Hsts=$true },
  @{ P='/ws';                                   Label='HTTPS WS proxy (502)';   Code=502; CT=$null;                      CC=$null;                                 Iso=$false; Hsts=$true }
)
foreach ($s in $specs) {
  $h = Head $s.Label ($tls + $s.P) @('-k')
  $status = if ($h.Count -gt 0) { [int]([regex]::Match($h[0], '^HTTP/\S+\s+(\d+)').Groups[1].Value) } else { -1 }
  Assert $s.Label 'status' $status $s.Code
  if ($s.CT) { Assert $s.Label 'Content-Type' (Hdr $h 'Content-Type') $s.CT }
  if ($s.CC) { Assert $s.Label 'Cache-Control' (Hdr $h 'Cache-Control') $s.CC }
  if ($s.Hsts) { Assert $s.Label 'HSTS' (Hdr $h 'Strict-Transport-Security') 'max-age=31536000; includeSubDomains' }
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

# --- HTTP/2 ----------------------------------------------------------------
# Windows 自带的 curl.exe 是 Schannel 构建，未编译 HTTP/2 支持，--http2 会直接报
# "the installed libcurl version does not support this"；所以这里只记录协商结果，
# HTTP/2 由 run-nginx-http2-probe.ps1（curlimages/curl 容器，带 nghttp2）单独验证。
$h2 = Head 'TLS protocol actually negotiated (Windows curl build)' "$tls/" @('-k')
if ($h2.Count -gt 0) { L '# [NOTE] status line above shows the negotiated protocol; Windows curl has no HTTP/2 support.' }

# --- gzip over TLS ----------------------------------------------------------
$a = @('-sS','-k','-D','-','-o','NUL','-H','Accept-Encoding: gzip',($tls + '/assets/main-C9WOsjwt.js'))
L ""; L "### gzip probe over TLS /assets/main-C9WOsjwt.js"; L ("$ curl.exe " + ($a -join ' '))
$r = Invoke-Curl $a
foreach ($l in $r.Out) { L $l }
L "# curl exit: $($r.Code)"
Assert 'gzip (TLS) main.js' 'Content-Encoding' (Hdr $r.Out 'Content-Encoding') 'gzip'

L ""; L ('#'*100); L "# summary: $checks assertions, $($fails.Count) failed"
foreach ($f in $fails) { L "# FAILED: $f" }
L ""; L "# container stdout/stderr:"
(& docker logs $name 2>&1) | ForEach-Object { L $_.ToString().TrimEnd() }

Write-NoBom (Join-Path $res 'nginx-headers-https.txt') (($log -join "`r`n") + "`r`n")
Write-Output "saved: $(Join-Path $res 'nginx-headers-https.txt')"
Write-Output "checks=$checks failures=$($fails.Count)"
$fails | ForEach-Object { Write-Output "FAIL: $_" }
Write-Output "# container '$name' left RUNNING for nginx -T capture; remove with: docker rm -f $name"
