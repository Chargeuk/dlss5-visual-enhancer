[CmdletBinding(DefaultParameterSetName = 'Dll')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'Dll')]
    [string]$DllPath,

    [Parameter(Mandatory = $true, ParameterSetName = 'Archive')]
    [string]$ArchivePath
)

$ErrorActionPreference = 'Stop'
$expectedHash = 'CDFA6C1EC784867182164C7836F324F087B5C9F374D0C9FE46F54999FEABF3ED'
$runtimeDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) 'bin\runtime\dlssnr'
$target = Join-Path $runtimeDirectory 'nvngx_dlssnr.dll'

if (-not (Test-Path -LiteralPath $runtimeDirectory -PathType Container)) {
    throw "Existing runtime directory not found: $runtimeDirectory"
}
if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
    throw "Existing runtime DLL not found: $target"
}

$stage = Join-Path $runtimeDirectory ('.nvngx_dlssnr.' + [guid]::NewGuid().ToString('N') + '.tmp')
$sourceStream = $null
$stageStream = $null
$archive = $null
try {
    if ($PSCmdlet.ParameterSetName -eq 'Archive') {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [System.IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $ArchivePath).ProviderPath)
        $entries = @($archive.Entries | Where-Object { $_.FullName -ceq 'bin/runtime/dlssnr/nvngx_dlssnr.dll' })
        if ($entries.Count -ne 1) {
            throw 'Archive must contain exactly one bin/runtime/dlssnr/nvngx_dlssnr.dll entry.'
        }
        $sourceStream = $entries[0].Open()
    }
    else {
        $sourceStream = [System.IO.File]::OpenRead((Resolve-Path -LiteralPath $DllPath).ProviderPath)
    }

    # Stage on the destination volume so replacement and backup are one atomic operation.
    $stageStream = [System.IO.File]::Open($stage, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    $sourceStream.CopyTo($stageStream)
    $stageStream.Dispose()
    $stageStream = $null
    $sourceStream.Dispose()
    $sourceStream = $null
    if ($null -ne $archive) { $archive.Dispose(); $archive = $null }

    $stagedHash = (Get-FileHash -LiteralPath $stage -Algorithm SHA256).Hash
    if ($stagedHash -ne $expectedHash) {
        throw "DLL SHA256 mismatch. Expected $expectedHash; got $stagedHash."
    }
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -eq $expectedHash) {
        Write-Host "DLL is already up to date: $target"
        return
    }

    # A unique adjacent backup preserves the previous DLL without overwriting earlier backups.
    do {
        $backup = Join-Path $runtimeDirectory ('nvngx_dlssnr.dll.backup.' + [guid]::NewGuid().ToString('N'))
    } while (Test-Path -LiteralPath $backup)
    [System.IO.File]::Replace($stage, $target, $backup)
    Write-Host "Installed DLL: $target"
    Write-Host "Previous DLL backup: $backup"
}
finally {
    if ($null -ne $stageStream) { $stageStream.Dispose() }
    if ($null -ne $sourceStream) { $sourceStream.Dispose() }
    if ($null -ne $archive) { $archive.Dispose() }
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Force }
}
