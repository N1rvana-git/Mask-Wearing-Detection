# 口罩检测系统 - Docker部署脚本
# 自动化构建和部署整个应用栈

param(
    [switch]$Build = $false,
    [switch]$SkipFrontend = $false,
    [switch]$Start = $false,
    [switch]$Stop = $false,
    [switch]$Restart = $false,
    [switch]$Logs = $false,
    [switch]$Clean = $false
)

$ErrorActionPreference = "Stop"

# 颜色输出函数
function Write-ColorOutput($ForegroundColor) {
    $fc = $host.UI.RawUI.ForegroundColor
    $host.UI.RawUI.ForegroundColor = $ForegroundColor
    if ($args) {
        Write-Output $args
    } else {
        $input | Write-Output
    }
    $host.UI.RawUI.ForegroundColor = $fc
}

function Write-Info($message) {
    Write-ColorOutput Cyan "ℹ️ $message"
}

function Write-Success($message) {
    Write-ColorOutput Green "✅ $message"
}

function Write-Warning($message) {
    Write-ColorOutput Yellow "⚠️ $message"
}

function Write-Error($message) {
    Write-ColorOutput Red "❌ $message"
}

# 检查Docker是否可用
function Test-DockerAvailable {
    try {
        docker version | Out-Null
        if ($LASTEXITCODE -ne 0) {
            return $false
        }
        docker compose version | Out-Null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
}

function Get-HttpPort {
    if ($env:HTTP_PORT -and $env:HTTP_PORT.Trim()) {
        return $env:HTTP_PORT.Trim()
    }
    return "8080"
}

# 构建前端静态发布包 edge-web/dist
function Build-FrontendDist {
    $distIndex = Join-Path "edge-web" (Join-Path "dist" "index.html")
    if ($SkipFrontend) {
        if (-not (Test-Path $distIndex)) {
            Write-Warning "已指定 -SkipFrontend，但未找到 $distIndex；启动后 Nginx 将返回 404。"
        } else {
            Write-Info "已跳过前端构建（使用现有 edge-web/dist）"
        }
        return
    }

    Write-Info "开始构建前端静态包 edge-web/dist ..."
    Push-Location "edge-web"
    try {
        npm ci
        if ($LASTEXITCODE -ne 0) {
            Write-Error "edge-web npm ci 失败"
            exit 1
        }
        npm run build:prod
        if ($LASTEXITCODE -ne 0) {
            Write-Error "edge-web npm run build:prod 失败"
            exit 1
        }
    }
    finally {
        Pop-Location
    }

    if (-not (Test-Path $distIndex)) {
        Write-Error "前端构建完成但未生成 $distIndex"
        exit 1
    }
    Write-Success "前端静态包 edge-web/dist 构建成功"
}

# 构建Docker镜像
function Build-DockerImages {
    Build-FrontendDist

    Write-Info "开始通过 docker compose build 构建服务镜像（mask-detection-backend:phase5）..."
    docker compose build

    if ($LASTEXITCODE -eq 0) {
        Write-Success "应用镜像构建成功"
    } else {
        Write-Error "应用镜像构建失败"
        exit 1
    }
}

# 启动服务
function Start-Services {
    $distIndex = Join-Path "edge-web" (Join-Path "dist" "index.html")
    if (-not (Test-Path $distIndex)) {
        Write-Error "缺少 $distIndex，请先运行 .\deployment\scripts\deploy.ps1 -Build 或在 edge-web 目录执行 npm ci && npm run build:prod"
        exit 1
    }

    Write-Info "启动Docker Compose服务..."
    docker compose up -d

    if ($LASTEXITCODE -eq 0) {
        Write-Success "服务启动成功"
        Write-Info "等待服务就绪..."
        Start-Sleep -Seconds 10

        # 检查服务状态
        Write-Info "检查服务状态..."
        docker compose ps

        $httpPort = Get-HttpPort
        Write-Info "服务访问地址:"
        Write-ColorOutput Green "🌐 前端页面: http://localhost:$httpPort/index.html"
        Write-ColorOutput Green "❤️ 健康检查: http://localhost:$httpPort/api/health"
        Write-ColorOutput Green "🔌 WebSocket: ws://localhost:$httpPort/ws"
    } else {
        Write-Error "服务启动失败"
        exit 1
    }
}

# 停止服务
function Stop-Services {
    Write-Info "停止Docker Compose服务..."
    docker compose down

    if ($LASTEXITCODE -eq 0) {
        Write-Success "服务已停止"
    } else {
        Write-Error "服务停止失败"
    }
}

# 重启服务
function Restart-Services {
    Write-Info "重启服务..."
    Stop-Services
    Start-Sleep -Seconds 5
    Start-Services
}

# 查看日志
function Show-Logs {
    Write-Info "显示服务日志..."
    docker compose logs -f
}

# 清理资源
function Clean-Resources {
    Write-Warning "这将停止并删除本项目的 Compose 容器与卷，并尝试移除 mask-detection-backend:phase5 镜像，确定要继续吗? (y/N)"
    $confirmation = Read-Host

    if ($confirmation -eq 'y' -or $confirmation -eq 'Y') {
        Write-Info "停止并删除容器..."
        docker compose down -v --remove-orphans

        Write-Info "移除项目后端镜像 mask-detection-backend:phase5 ..."
        $imageId = docker images -q mask-detection-backend:phase5
        if ($imageId) {
            docker rmi mask-detection-backend:phase5
        }

        Write-Success "清理完成"
    } else {
        Write-Info "取消清理操作"
    }
}

# 主逻辑
Write-Info "口罩检测系统 Docker 部署工具"
Write-Info "================================"

# 检查Docker可用性
if (-not (Test-DockerAvailable)) {
    Write-Error "Docker不可用，请先启动Docker Desktop"
    Write-Info "运行以下命令启动Docker Desktop:"
    Write-ColorOutput Yellow ".\deployment\scripts\start-docker.ps1"
    exit 1
}

# 切换到项目根目录
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $projectRoot

# 根据参数执行相应操作
if ($Build) {
    Build-DockerImages
}
elseif ($Start) {
    Start-Services
}
elseif ($Stop) {
    Stop-Services
}
elseif ($Restart) {
    Restart-Services
}
elseif ($Logs) {
    Show-Logs
}
elseif ($Clean) {
    Clean-Resources
}
else {
    Write-Info "使用方法:"
    Write-ColorOutput White "  .\deployment\scripts\deploy.ps1 -Build                 # 构建 edge-web/dist 与后端镜像"
    Write-ColorOutput White "  .\deployment\scripts\deploy.ps1 -Build -SkipFrontend   # 仅构建后端镜像（复用已有 dist）"
    Write-ColorOutput White "  .\deployment\scripts\deploy.ps1 -Start                 # 启动服务"
    Write-ColorOutput White "  .\deployment\scripts\deploy.ps1 -Stop                  # 停止服务"
    Write-ColorOutput White "  .\deployment\scripts\deploy.ps1 -Restart               # 重启服务"
    Write-ColorOutput White "  .\deployment\scripts\deploy.ps1 -Logs                  # 查看日志"
    Write-ColorOutput White "  .\deployment\scripts\deploy.ps1 -Clean                 # 清理本项目容器/卷与后端镜像"
    Write-Info ""
    Write-Info "快速开始:"
    Write-ColorOutput Yellow "  1. .\deployment\scripts\deploy.ps1 -Build"
    Write-ColorOutput Yellow "  2. .\deployment\scripts\deploy.ps1 -Start"
}
