#Requires -Version 5.1
<#
.SYNOPSIS
Restores all datasets and split manifests from the public GitHub release.
.PARAMETER KeepArchives
Retains the verified ZIP files in .dataset-downloads.
#>
[CmdletBinding()]
param([switch]$KeepArchives)

$ErrorActionPreference = 'Stop'
$project = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
$release = 'https://github.com/kusan-139/AI-Powered-Medical-Image-Analysis/releases/download/datasets-20261213'
$indexHash = 'bf6fb2fc662da9710de23245a0fe724c1dea31f464bad907a8931999c0d93141'
$curl = (Get-Command curl.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
Add-Type -AssemblyName System.IO.Compression.FileSystem

if (!(Test-Path -LiteralPath (Join-Path $project 'main.py') -PathType Leaf)) {
    throw "Run this script from a checkout containing main.py. Checked $project"
}

function Get-LocalDirectory {
    param([string]$Path)

    if (!(Test-Path -LiteralPath $Path)) {
        [void][IO.Directory]::CreateDirectory($Path)
    }
    $item = Get-Item -LiteralPath $Path -Force
    if (!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a regular directory at $Path"
    }
    $item.FullName
}

function Receive-ReleaseFile {
    param([string]$Name, [string]$Path, [switch]$Resume)

    $options = @('--fail', '--location', '--retry', '3', '--proto', '=https', '--proto-redir', '=https')
    if ($Resume -and (Test-Path -LiteralPath $Path -PathType Leaf)) {
        $options += @('--continue-at', '-')
    }
    & $curl @options --output $Path "$release/$Name"
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $Name (curl exit $LASTEXITCODE). Run the script again to retry."
    }
}

function Get-DatasetHash {
    param([string]$Path, [IO.Stream]$Stream)

    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        if ($Stream) {
            $bytes = $hasher.ComputeHash($Stream)
        }
        else {
            $file = [IO.File]::OpenRead($Path)
            try {
                $bytes = $hasher.ComputeHash($file)
            }
            finally {
                $file.Dispose()
            }
        }
        [BitConverter]::ToString($bytes).Replace('-', '').ToLowerInvariant()
    }
    finally {
        $hasher.Dispose()
    }
}

function Restore-Archive {
    param([string]$Path, [int]$ExpectedFiles)

    $archive = [IO.Compression.ZipFile]::OpenRead($Path)
    try {
        if ($archive.Entries.Count -ne $ExpectedFiles) {
            throw "Unexpected entry count in $Path"
        }
        foreach ($entry in $archive.Entries) {
            $name = $entry.FullName
            if ($name -notmatch '^data/[^/]+/.+' -or $name -match '[\\:]|(^|/)(\.|\.\.)(/|$)' -or !$entry.Name) {
                throw "Unexpected archive path: $name"
            }

            $directory = $project
            $segments = $name.Split('/')
            foreach ($segment in $segments[0..($segments.Length - 2)]) {
                $directory = Join-Path $directory $segment
                if ($verifiedDirectories.Add($directory)) {
                    [void](Get-LocalDirectory $directory)
                }
            }
            $target = Join-Path $directory $entry.Name
            if (Test-Path -LiteralPath $target) {
                $existing = Get-Item -LiteralPath $target -Force
                if ($existing.PSIsContainer -or ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
                    $existing.Length -ne $entry.Length) {
                    throw "Existing path differs from the archive: $target"
                }
                $stream = $entry.Open()
                try {
                    if ((Get-DatasetHash -Path $target) -ne (Get-DatasetHash -Stream $stream)) {
                        throw "Existing file differs from the archive: $target"
                    }
                }
                finally {
                    $stream.Dispose()
                }
                continue
            }

            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $extractionTemp, $true)
            [IO.File]::Move($extractionTemp, $target)
        }
    }
    finally {
        $archive.Dispose()
    }
}

$cache = Get-LocalDirectory (Join-Path $project '.dataset-downloads')
$lockPath = Join-Path $cache 'restore.lock'
try {
    $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
}
catch {
    throw "Cannot lock $cache. Close any other dataset restore before retrying."
}

$extractionTemp = Join-Path $cache ([IO.Path]::GetRandomFileName())
$verifiedDirectories = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
try {
    $indexPath = Join-Path $cache 'dataset-index.json'
    Receive-ReleaseFile 'dataset-index.json' $indexPath
    if ((Get-DatasetHash -Path $indexPath) -ne $indexHash) {
        throw 'The dataset index failed SHA-256 verification.'
    }
    $index = Get-Content -LiteralPath $indexPath -Raw | ConvertFrom-Json
    $archives = @($index.archives)
    if ($archives.Count -ne 19) {
        throw "Expected 19 dataset archives, found $($archives.Count)."
    }

    $number = 0
    foreach ($part in $archives) {
        $number += 1
        Write-Host "[$number/$($archives.Count)] $($part.name)"
        if ($part.name -notmatch '^[a-z0-9-]+\.zip$' -or $part.sha256 -notmatch '^[a-f0-9]{64}$' -or $part.bytes -le 0) {
            throw 'The dataset index contains an invalid archive record.'
        }
        $zip = Join-Path $cache $part.name
        $partial = "$zip.partial"
        if (!(Test-Path -LiteralPath $zip -PathType Leaf)) {
            if (!(Test-Path -LiteralPath $partial -PathType Leaf) -or (Get-Item -LiteralPath $partial).Length -lt $part.bytes) {
                Receive-ReleaseFile $part.name $partial -Resume
            }
            if ((Get-Item -LiteralPath $partial).Length -ne $part.bytes -or
                (Get-DatasetHash -Path $partial) -ne $part.sha256) {
                throw "ZIP failed verification. Remove $partial and rerun the script."
            }
            [IO.File]::Move($partial, $zip)
        }
        elseif ((Get-Item -LiteralPath $zip).Length -ne $part.bytes -or (Get-DatasetHash -Path $zip) -ne $part.sha256) {
            throw "Cached ZIP failed verification. Remove $zip and rerun the script."
        }

        Restore-Archive $zip $part.files
        if (!$KeepArchives) {
            Remove-Item -LiteralPath $zip
        }
    }
    Write-Host "Restored $($index.files) files in $(Join-Path $project 'data')."
}
finally {
    if (Test-Path -LiteralPath $extractionTemp -PathType Leaf) {
        Remove-Item -LiteralPath $extractionTemp
    }
    $lock.Dispose()
}
