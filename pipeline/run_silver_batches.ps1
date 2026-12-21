[CmdletBinding(DefaultParameterSetName='Split')]
param(
    [Parameter(ParameterSetName='Split')][string]$Template,
    [Parameter(ParameterSetName='Manifest', Mandatory)][string]$Manifest,
    [Parameter(ParameterSetName='Split')][string]$ServerUploadedAt,
    [string]$Output,
    [string]$RawRoot,
    [string]$OcrPython,
    [string]$OdaPath,
    [string]$ProcessingGroup,
    [ValidateRange(1,5000)][int]$BatchSize = 5000,
    [ValidateSet('cpu','gpu')][string]$OcrDevice = 'cpu'
)

$ErrorActionPreference = 'Stop'
$runStartedAt = [DateTimeOffset]::UtcNow
if (!$Output) { $Output = Join-Path $PSScriptRoot "../outputs/silver-batches-$($runStartedAt.ToOffset([TimeSpan]::FromHours(7)).ToString('yyyyMMdd-HHmmss'))" }
if (!$RawRoot) { throw 'Provide -RawRoot with the source directory.' }
if (!$OcrPython) { $OcrPython = (Get-Command python.exe -CommandType Application -ErrorAction Stop).Source }
if (!$Template -and !$Manifest) { throw 'Provide -Template or -Manifest.' }

$Output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$RawRoot = (Resolve-Path -LiteralPath $RawRoot).Path
$OcrPython = (Resolve-Path -LiteralPath $OcrPython).Path
if ($OdaPath) { $OdaPath = (Resolve-Path -LiteralPath $OdaPath).Path }
if (Test-Path -LiteralPath $Output) { throw "Choose a new output directory: $Output" }
if (!$Manifest) { $Template = (Resolve-Path -LiteralPath $Template).Path }
New-Item -ItemType Directory -Path $Output | Out-Null
if (!$Manifest) {
    $split = Join-Path $Output 'templates'
    $uploadOverride = if ($ServerUploadedAt) { $ServerUploadedAt } else { '-' }
    $splitArgs = @($Template, $split, $BatchSize, $uploadOverride, $runStartedAt.ToString('yyyy-MM-ddTHH:mm:ss.fffZ'), $RawRoot)
    & node (Join-Path $PSScriptRoot 'split_silver_template.mjs') @splitArgs
    if ($LASTEXITCODE -ne 0) { throw "Template splitter failed with exit code $LASTEXITCODE" }
    $Manifest = Join-Path $split 'manifest.json'
}

$Manifest = (Resolve-Path -LiteralPath $Manifest).Path
$source = Get-Content -LiteralPath $Manifest -Encoding utf8 -Raw | ConvertFrom-Json
$batches = @($source.batches | Where-Object { !$ProcessingGroup -or $_.processing_group -eq $ProcessingGroup })
if (!$batches.Count) { throw "No matching batches in $Manifest" }
$ids = @{}
$directories = @{}
foreach ($batch in $batches) {
    $outputName = $batch.batch_id
    if ($source.layout_version -eq 2) {
        $outputName = $batch.output_dir
        if ($outputName -cnotmatch '^([a-z0-9][a-z0-9_-]*)/([a-z0-9][a-z0-9-]*)_([0-9]{8}T[0-9]{9}Z)/chunk-([0-9]{3,})$' -or
            $Matches[2] -cne $batch.processing_group -or
            $batch.batch_id -cne $outputName.Replace('/', ':') -or
            $batch.template_file -cne "$outputName.jsonl" -or
            ($outputName.Split('/') | Where-Object { $_ -match '^(con|prn|aux|nul|com[1-9]|lpt[1-9])$' }) -or
            $batch.record_count -lt 1 -or $batch.record_count -gt 5000) {
            throw "Invalid project chunk: $($batch.batch_id)"
        }
    } else {
        if ($batch.batch_id -notmatch '^[a-z0-9][a-z0-9-]*-part-[0-9]+$' -or
            $batch.template_file -cne "$($batch.batch_id).jsonl") {
            throw "Invalid batch: $($batch.batch_id)"
        }
        if ($batch.processing_group -eq 'anh-ocr') {
            $outputName = $outputName -replace '^anh-ocr(?=-part-)', 'anh-raster'
        }
    }
    if ($ids.ContainsKey($batch.batch_id) -or $directories.ContainsKey($outputName)) {
        throw "Duplicate batch: $($batch.batch_id)"
    }
    $ids[$batch.batch_id] = $outputName
    $directories[$outputName] = $true
    $file = Join-Path (Split-Path -Parent $Manifest) $batch.template_file
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing batch template: $file" }
}

$oldPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = "$PSScriptRoot;$([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')))"
try {
    foreach ($batch in $batches) {
        $file = Join-Path (Split-Path -Parent $Manifest) $batch.template_file
        $run = Join-Path $Output $ids[$batch.batch_id]
        New-Item -ItemType Directory -Path (Split-Path -Parent $run) -Force | Out-Null
        $options = @('-m','silver_transfer','run','--template',$file,'--raw-root',$RawRoot,
            '--out',$run,'--recover','--auto-convert','--index')
        if ($OdaPath) { $options += @('--oda-path',$OdaPath) }
        if ($batch.processing_group -eq 'anh-ocr') { $options += '--defer-handoff' }
        if ($batch.processing_group -in @('anh-ocr','pdf','archive')) {
            $options += @('--ocr','paddle','--ocr-device',$OcrDevice)
        }
        Write-Output "Processing $($batch.batch_id) ($($batch.record_count) records)"
        & $OcrPython @options
        if ($LASTEXITCODE -ne 0) { throw "Batch $($batch.batch_id) failed with exit code $LASTEXITCODE" }
        if ($batch.processing_group -eq 'anh-ocr') {
            $withoutText = & $OcrPython -m core.processing.image_outputs (Join-Path $run 'silver_filled.jsonl') --prepare
            if ($LASTEXITCODE -ne 0) { throw "OCR result split failed for $($batch.batch_id)" }
            foreach ($part in @($run, $withoutText)) {
                $silver = Join-Path $part 'silver_filled.jsonl'
                if ((Get-Item -LiteralPath $silver).Length -eq 0) { continue }
                & $OcrPython -m silver_transfer index build --silver $silver --raw-root $RawRoot --out (Join-Path $part 'search')
                if ($LASTEXITCODE -ne 0) { throw "Index failed for $part" }
                & $OcrPython -m silver_transfer finalize --silver $silver --raw-root $RawRoot --out (Join-Path $part 'handoff')
                if ($LASTEXITCODE -ne 0) { throw "Finalize failed for $part" }
            }
        }
        Write-Output "Silver JSONL: $run/silver_filled.jsonl"
    }
    if ($source.layout_version -eq 2) {
        $exportArgs = @('-m','silver_transfer.export_silver_upload','--run',$Output,'--manifest',$Manifest)
        if ($ProcessingGroup) { $exportArgs += @('--processing-group',$ProcessingGroup) }
        & $OcrPython @exportArgs
        if ($LASTEXITCODE -ne 0) { throw "Upload export failed with exit code $LASTEXITCODE" }
    }
} finally {
    $env:PYTHONPATH = $oldPythonPath
}
