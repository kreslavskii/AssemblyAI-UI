param(
    [switch]$SkipZip
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildRoot = Join-Path $Root "build\windows-portable"
$DistRoot = Join-Path $BuildRoot "dist"
$WorkPath = Join-Path $BuildRoot "pyinstaller"
$SpecPath = Join-Path $BuildRoot "spec"
$PortableRoot = Join-Path $Root "AssemblyAI_Portable"
$ZipPath = Join-Path $Root "AssemblyAI_Portable.zip"
$ArchiveRoot = Join-Path $Root "old\portable-builds"

function Remove-TreeSafely {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$AllowedParent
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }

    $resolvedPath = (Resolve-Path -LiteralPath $Path).Path
    $resolvedParent = (Resolve-Path -LiteralPath $AllowedParent).Path

    if ($resolvedPath -eq $resolvedParent) {
        throw "Refusing to remove parent directory: $resolvedPath"
    }

    if (-not $resolvedPath.StartsWith($resolvedParent.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove '$resolvedPath' outside '$resolvedParent'"
    }

    Remove-Item -LiteralPath $resolvedPath -Recurse -Force
}

function Move-ArtifactToArchiveSafely {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$ArchiveRoot,
        [Parameter(Mandatory = $true)][string]$AllowedParent,
        [Parameter(Mandatory = $true)][string]$Stamp
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }

    $resolvedPath = (Resolve-Path -LiteralPath $Path).Path
    $resolvedParent = (Resolve-Path -LiteralPath $AllowedParent).Path

    if ($resolvedPath -eq $resolvedParent) {
        throw "Refusing to archive parent directory: $resolvedPath"
    }

    if (-not $resolvedPath.StartsWith($resolvedParent.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to archive '$resolvedPath' outside '$resolvedParent'"
    }

    New-Item -ItemType Directory -Force -Path $ArchiveRoot | Out-Null

    $leaf = Split-Path -Leaf $resolvedPath
    $destination = Join-Path $ArchiveRoot "$Stamp`_$leaf"
    $counter = 2
    while (Test-Path -LiteralPath $destination) {
        $destination = Join-Path $ArchiveRoot "$Stamp`_$counter`_$leaf"
        $counter += 1
    }

    Move-Item -LiteralPath $resolvedPath -Destination $destination -Force
    Write-Host "Archived previous artifact: $destination"
}

function Compress-WithRetry {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$DestinationPath
    )

    for ($attempt = 1; $attempt -le 5; $attempt++) {
        try {
            Compress-Archive -LiteralPath $Path -DestinationPath $DestinationPath -Force
            return
        }
        catch {
            if ($attempt -eq 5) {
                throw
            }
            Write-Warning "Zip attempt $attempt failed: $($_.Exception.Message)"
            Start-Sleep -Seconds 3
        }
    }
}

function Resolve-FfmpegTool {
    param(
        [Parameter(Mandatory = $true)][string]$Name
    )

    $knownPath = Join-Path "C:\ProgramData\chocolatey\lib\ffmpeg\tools\ffmpeg\bin" "$Name.exe"
    if (Test-Path -LiteralPath $knownPath) {
        return (Resolve-Path -LiteralPath $knownPath).Path
    }

    $command = Get-Command "$Name.exe" -ErrorAction SilentlyContinue
    if ($command -and (Test-Path -LiteralPath $command.Source)) {
        return (Resolve-Path -LiteralPath $command.Source).Path
    }

    return $null
}

function Copy-FfmpegTools {
    param(
        [Parameter(Mandatory = $true)][string]$PortableRoot
    )

    $ffmpeg = Resolve-FfmpegTool -Name "ffmpeg"
    $ffprobe = Resolve-FfmpegTool -Name "ffprobe"

    if (-not $ffmpeg -or -not $ffprobe) {
        throw "ffmpeg and ffprobe are required for the portable package."
    }

    $targetDir = Join-Path $PortableRoot "tools\ffmpeg\bin"
    New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
    Copy-Item -LiteralPath $ffmpeg -Destination (Join-Path $targetDir "ffmpeg.exe") -Force
    Copy-Item -LiteralPath $ffprobe -Destination (Join-Path $targetDir "ffprobe.exe") -Force
    $license = Join-Path (Split-Path (Split-Path $ffmpeg -Parent) -Parent) "LICENSE"
    if (-not (Test-Path -LiteralPath $license)) {
        throw "FFmpeg LICENSE must be present next to its bin directory."
    }
    Copy-Item -LiteralPath $license -Destination (Join-Path (Split-Path $targetDir -Parent) "LICENSE") -Force
    $ffmpegReadme = Join-Path (Split-Path $license -Parent) "README.txt"
    if (Test-Path -LiteralPath $ffmpegReadme) {
        Copy-Item -LiteralPath $ffmpegReadme -Destination (Join-Path (Split-Path $targetDir -Parent) "README.txt") -Force
    }
    Write-Host "Bundled ffmpeg tools: $targetDir"
}

$previousEnvironment = $env:UV_PROJECT_ENVIRONMENT
Push-Location $Root
try {
    if (Test-Path -LiteralPath (Join-Path $Root "repair_repository.py")) {
        & uv run --no-project --python 3.12 python repair_repository.py --check
        if ($LASTEXITCODE -ne 0) { throw "Restore repository names before building." }
    }
    $archiveStamp = Get-Date -Format "yyyyMMdd_HHmmss"
    Remove-TreeSafely -Path $BuildRoot -AllowedParent $Root
    Move-ArtifactToArchiveSafely -Path $PortableRoot -ArchiveRoot $ArchiveRoot -AllowedParent $Root -Stamp $archiveStamp
    Move-ArtifactToArchiveSafely -Path $ZipPath -ArchiveRoot $ArchiveRoot -AllowedParent $Root -Stamp $archiveStamp
    Move-ArtifactToArchiveSafely -Path "$ZipPath.sha256" -ArchiveRoot $ArchiveRoot -AllowedParent $Root -Stamp $archiveStamp

    New-Item -ItemType Directory -Force -Path $BuildRoot, $DistRoot, $WorkPath, $SpecPath | Out-Null
    # Keep packaging isolated from the editor's environment and obsolete packages.
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $BuildRoot ".venv"

    $pyinstallerArgs = @(
        "run",
        "--locked",
        "--python", "3.12",
        "--no-dev",
        "--group", "build",
        "python", "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name", "AssemblyAI",
        "--distpath", $DistRoot,
        "--workpath", $WorkPath,
        "--specpath", $SpecPath,
        "--collect-all", "nicegui",
        "--exclude-module", "nicegui.testing",
        "--exclude-module", "pytest",
        "--exclude-module", "playwright",
        "--collect-submodules", "uvicorn",
        "--collect-submodules", "engineio",
        "--collect-submodules", "socketio",
        "--hidden-import", "tkinter",
        "--hidden-import", "tkinter.filedialog",
        "--collect-all", "assemblyai",
        "--collect-all", "deepgram",
        "--collect-all", "openai",
        "--add-data", "$Root\src\prompts.yaml;src",
        "--add-data", "$Root\openai_smart_client\openai_config.yaml;openai_smart_client",
        "src\__main__.py"
    )

    & uv @pyinstallerArgs
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }

    $appDist = Join-Path $DistRoot "AssemblyAI"
    if (-not (Test-Path -LiteralPath (Join-Path $appDist "AssemblyAI.exe"))) {
        throw "AssemblyAI.exe was not created at $appDist"
    }

    New-Item -ItemType Directory -Force -Path $PortableRoot | Out-Null
    Get-ChildItem -LiteralPath $appDist -Force | Copy-Item -Destination $PortableRoot -Recurse -Force

    $configDir = Join-Path $PortableRoot "config"
    New-Item -ItemType Directory -Force -Path $configDir | Out-Null
    Copy-Item -LiteralPath (Join-Path $Root "src\prompts.yaml") -Destination (Join-Path $configDir "prompts.yaml") -Force
    Copy-Item -LiteralPath (Join-Path $Root "openai_smart_client\openai_config.yaml") -Destination (Join-Path $configDir "openai_config.yaml") -Force
    Copy-Item -LiteralPath (Join-Path $Root ".env.example") -Destination (Join-Path $PortableRoot ".env.example") -Force
    Copy-Item -LiteralPath (Join-Path $Root "tools\portable\Start-AssemblyAI.cmd") -Destination (Join-Path $PortableRoot "Start-AssemblyAI.cmd") -Force
    Copy-Item -LiteralPath (Join-Path $Root "tools\portable\README_PORTABLE.md") -Destination (Join-Path $PortableRoot "README_PORTABLE.md") -Force
    Copy-FfmpegTools -PortableRoot $PortableRoot

    if (-not $SkipZip) {
        Compress-WithRetry -Path $PortableRoot -DestinationPath $ZipPath
        $checksum = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        [IO.File]::WriteAllText("$ZipPath.sha256", "$checksum  AssemblyAI_Portable.zip`n", [Text.UTF8Encoding]::new($false))
    }

    Write-Host "Portable package: $PortableRoot"
    if (-not $SkipZip) {
        Write-Host "Portable archive: $ZipPath"
    }
}
finally {
    $env:UV_PROJECT_ENVIRONMENT = $previousEnvironment
    Pop-Location
}
