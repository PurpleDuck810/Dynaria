param(
    [string]$Version = "",
    [string[]]$IncludeWeights = @()
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Version)) {
    $verFile = Join-Path $Root "VERSION.txt"
    if (Test-Path $verFile) {
        $Version = (Get-Content $verFile -Raw -Encoding UTF8).Trim()
    } else {
        $Version = "v1.2.1"
    }
}

$PatchName = "Dynaria-$Version-Patch"
$PatchDir = Join-Path $Root "release\$PatchName"
$ZipPath = Join-Path $Root "release\$PatchName.zip"

if (Test-Path $PatchDir) { Remove-Item -Recurse -Force $PatchDir }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
New-Item -ItemType Directory -Force -Path `
    $PatchDir, "$PatchDir\src", "$PatchDir\scripts", "$PatchDir\docs", "$PatchDir\configs" | Out-Null

Write-Output "=== 1. 复制 $Version 增量源码、文档与配置（不重打 500MB Python 与离线缓存） ==="
foreach ($rf in @("VERSION.txt", "app.py", "README.md", "CREDITS.md", "LICENSE")) {
    $srcP = Join-Path $Root $rf
    if (Test-Path $srcP) { Copy-Item $srcP (Join-Path $PatchDir $rf) -Force }
}
Copy-Item "$Root\src\*.py" "$PatchDir\src\" -Force
"" | Set-Content -Path "$PatchDir\src\__init__.py" -Encoding UTF8
Copy-Item "$Root\scripts\*.py" "$PatchDir\scripts\" -Force
"" | Set-Content -Path "$PatchDir\scripts\__init__.py" -Encoding UTF8

foreach ($df in @("METHODOLOGY.md", "DYNODE_INTEGRATION.md")) {
    if (Test-Path "$Root\docs\$df") {
        Copy-Item "$Root\docs\$df" "$PatchDir\docs\$df" -Force
    }
}
if (Test-Path "$Root\configs\charting_rules.json") {
    Copy-Item "$Root\configs\charting_rules.json" "$PatchDir\configs\charting_rules.json" -Force
}

# 若本次小版本更新了权重文件，按需打入 models/
if ($IncludeWeights.Count -gt 0) {
    New-Item -ItemType Directory -Force -Path "$PatchDir\models" | Out-Null
    foreach ($w in $IncludeWeights) {
        $wp = Join-Path "$Root\models" $w
        if (-not (Test-Path $wp)) { throw "找不到要打包的权重文件: $wp" }
        Copy-Item $wp (Join-Path "$PatchDir\models" $w) -Force
        Write-Output "  [含权重增量] $w"
    }
}

Write-Output "=== 2. 生成最新版启动脚本、一键在线热更脚本与补丁说明 ==="
@"
@echo off
chcp 65001 >nul
title Dynaria $Version — Dynamix 三面统一 AI 辅助写谱助手
cd /d "%~dp0"

set "PYTHONNOUSERSITE=1"
set "HF_HOME=%~dp0hf_cache"
REM 若国内直连 HuggingFace 较慢，可取消下面这行注释启用镜像源：
REM set "HF_ENDPOINT=https://hf-mirror.com"
set "PATH=%~dp0tools;%~dp0python;%~dp0python\Scripts;%PATH%"

echo ========================================================
echo   Dynaria $Version — Dynamix 三面统一 AI 辅助写谱助手
echo   正在启动本地中文网页界面，请稍候（启动后自动打开浏览器）...
echo   使用期间请勿关闭本黑色窗口。
echo ========================================================
echo.

"%~dp0python\python.exe" "%~dp0app.py"
if errorlevel 1 (
    echo.
    echo [错误] 启动过程中出现异常，请将上方报错截图反馈至 GitHub Issue。
    pause
)
"@ | Set-Content -Path "$PatchDir\启动Dynaria写谱助手.bat" -Encoding UTF8

@'
@echo off
chcp 65001 >nul
title Dynaria 一键在线增量更新（保留 N卡GPU 环境与缓存）
cd /d "%~dp0"

echo ========================================================
echo   Dynaria 在线小版本增量更新工具
echo   * 仅下载约 0.3MB 代码热补丁包，100%% 保留：
echo     - 你已装好的 N 卡 GPU 版 PyTorch
echo     - hf_cache/ 离线底座缓存与 outputs/ 历史谱面
echo ========================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop';" ^
  "$cur = if (Test-Path 'VERSION.txt') { (Get-Content 'VERSION.txt' -Raw).Trim() } else { 'v1.2.0' };" ^
  "Write-Host ('当前本地版本: ' + $cur);" ^
  "$rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/PurpleDuck810/Dynaria/releases/latest' -Headers @{'User-Agent'='DynariaUpdater'};" ^
  "$tag = $rel.tag_name;" ^
  "Write-Host ('GitHub 最新版本: ' + $tag);" ^
  "if ($tag -eq $cur) { Write-Host '当前已是最新版本，无需更新！'; exit 0 };" ^
  "$asset = $rel.assets | Where-Object { $_.name -like 'Dynaria-*-Patch.zip' } | Select-Object -First 1;" ^
  "if (-not $asset) { Write-Host '最新 Release 未附带增量热补丁包，请前往 GitHub Releases 页面手动下载完整版。'; exit 1 };" ^
  "$tmpZip = Join-Path $env:TEMP $asset.name;" ^
  "$tmpDir = Join-Path $env:TEMP ('dynaria_patch_' + [guid]::NewGuid().ToString('N'));" ^
  "Write-Host ('正在下载增量热补丁: ' + $asset.name + ' (' + [math]::Round($asset.size/1KB,1) + ' KB)...');" ^
  "Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $tmpZip;" ^
  "Expand-Archive -Path $tmpZip -DestinationPath $tmpDir -Force;" ^
  "$srcRoot = $tmpDir; $sub = Get-ChildItem $tmpDir -Directory | Select-Object -First 1;" ^
  "if ($sub -and (Test-Path (Join-Path $sub.FullName 'app.py'))) { $srcRoot = $sub.FullName };" ^
  "Copy-Item -Path (Join-Path $srcRoot '*') -Destination $PWD -Recurse -Force;" ^
  "Get-ChildItem -Path $PWD -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue;" ^
  "Remove-Item -Force $tmpZip; Remove-Item -Recurse -Force $tmpDir;" ^
  "Write-Host ('[更新成功] Dynaria 已平滑升级至 ' + $tag + '！现在可双击「启动Dynaria写谱助手.bat」。');"

echo.
pause
'@ | Set-Content -Path "$PatchDir\一键更新Dynaria.bat" -Encoding UTF8

@"
================================================================
  Dynaria $Version 轻量增量热补丁包（基于 v1.2.0 便携版直接覆盖）
================================================================

【安装方法（3 秒完成，100% 保留你的 GPU 加速与模型缓存）】
1. 将本压缩包内的全部文件解压并覆盖到你原有的「Dynaria-v1.2.0-Portable」目录中
   （弹出“目标包含同名文件”时选择「替换目标中的文件」即可）。
2. 双击「启动Dynaria写谱助手.bat」即可享受 $Version 全部新特性。
3. 以后发布新的 v1.2.x 小版本时，直接双击本目录里的「一键更新Dynaria.bat」
   即可自动联网拉取几百 KB 的热补丁升级，无需再重下 580MB 完整包！

【注意】
- 本补丁包不包含 python/ 运行时与底层权重，必须覆盖到已有的 Dynaria v1.2.0 便携版目录。
- 首次下载的新用户请先下载 Dynaria-v1.2.0-Portable.zip，再覆盖本补丁或双击「一键更新Dynaria.bat」。
================================================================
"@ | Set-Content -Path "$PatchDir\热补丁使用说明.txt" -Encoding UTF8

# 同步最新版 AGENTS.md
if (Test-Path "$Root\release\Dynaria-v1.2.0-Portable\AGENTS.md") {
    Copy-Item "$Root\release\Dynaria-v1.2.0-Portable\AGENTS.md" "$PatchDir\AGENTS.md" -Force
}

Get-ChildItem -Path $PatchDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Output "=== 3. 打包轻量增量热补丁 ZIP（根层平铺，解压直接覆盖便携包目录无嵌套） ==="
Push-Location $PatchDir
try {
    & tar.exe -a -c -f $ZipPath *
    if ($LASTEXITCODE -ne 0) { throw "tar 打包失败" }
} finally {
    Pop-Location
}

$zipKB = (Get-Item $ZipPath).Length / 1KB
Write-Output ("`n[PATCH READY] 增量热补丁已生成: {0} ({1:N1} KB)" -f $ZipPath, $zipKB)
