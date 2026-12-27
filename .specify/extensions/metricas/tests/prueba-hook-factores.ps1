#Requires -Version 5.1
<#
.SYNOPSIS
    Prueba aislada del hook que registra los factores de escala tras specify.
.DESCRIPTION
    Usa un repositorio temporal y verifica la fila creada, la copia de factores,
    el contenido restante, y que una segunda ejecucion no duplique la fila.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$hook = Join-Path $repoRoot 'scripts/powershell/factores.ps1'
$work = Join-Path ([System.IO.Path]::GetTempPath()) "speckit-metricas-hook-factores-$PID"
$repo = Join-Path $work 'repo'
$data = Join-Path $repo 'metricas'
$failures = 0

function Assert-True([bool]$condition, [string]$label) {
    if ($condition) { Write-Host "OK     $label" -ForegroundColor Green }
    else { Write-Host "FALLA  $label" -ForegroundColor Red; $script:failures++ }
}

$oldMetricsDir = $env:METRICAS_DIR
$oldFeature = $env:SPECIFY_FEATURE
try {
    New-Item -ItemType Directory -Path $data -Force | Out-Null
    & git -C $repo init -q
    if ($LASTEXITCODE -ne 0) { throw 'No se pudo inicializar el repositorio Git temporal.' }
    $env:METRICAS_DIR = $data
    $env:SPECIFY_FEATURE = '007-nueva-funcionalidad'

    $header = 'proyecto,funcionalidad,fecha_calificacion,horas_estimadas,PREC,FLEX,RESL,TEAM,PMAT,RELY,DATA,CPLX,RUSE,DOCU,TIME,STOR,PVOL,ACAP,PCAP,PCON,APEX,PLEX,LTEX,TOOL,SITE,SCED,AIAS,SPMA,HWVR,NOVT,notas'
    $project = 'Demo,000-proyecto,,,L,N,H,VH,XH,,,,,,,,,,,,,,,,,,,,,Factores proyecto'
    [System.IO.File]::WriteAllText((Join-Path $data 'factores-cocomo.csv'), "$header`n$project`n", (New-Object System.Text.UTF8Encoding($false)))

    & $hook crear-fila
    $csvPath = Join-Path $data 'factores-cocomo.csv'
    $rows = @(Import-Csv -LiteralPath $csvPath -Encoding UTF8)
    $featureRows = @($rows | Where-Object { $_.funcionalidad -eq '007-nueva-funcionalidad' })
    Assert-True ($featureRows.Count -eq 1) 'crea exactamente una fila de funcionalidad'
    if ($featureRows.Count -eq 1) {
        $feature = $featureRows[0]
        Assert-True ($feature.proyecto -eq 'Demo') 'copia el nombre del proyecto'
        $copied = ($feature.PREC -eq 'L' -and $feature.FLEX -eq 'N' -and $feature.RESL -eq 'H' -and $feature.TEAM -eq 'VH' -and $feature.PMAT -eq 'XH')
        Assert-True $copied 'copia los cinco factores de escala'
        Assert-True ($feature.fecha_calificacion -match '^\d{2}-\d{2}-\d{4}$') 'fecha en formato DD-MM-AAAA'
        $blankColumns = @($feature.PSObject.Properties.Name | Where-Object { $_ -notin @('proyecto','funcionalidad','fecha_calificacion','PREC','FLEX','RESL','TEAM','PMAT') })
        $allBlank = $true
        foreach ($column in $blankColumns) { if (-not [string]::IsNullOrEmpty([string]$feature.$column)) { $allBlank = $false } }
        Assert-True $allBlank 'deja horas estimadas, multiplicadores y notas vacios'
    }

    & $hook crear-fila | Out-Null
    $rowsAfterRepeat = @(Import-Csv -LiteralPath $csvPath -Encoding UTF8 | Where-Object { $_.funcionalidad -eq '007-nueva-funcionalidad' })
    Assert-True ($rowsAfterRepeat.Count -eq 1) 'no duplica la fila al ejecutar el hook de nuevo'
} finally {
    if ($null -eq $oldMetricsDir) { Remove-Item Env:METRICAS_DIR -ErrorAction SilentlyContinue } else { $env:METRICAS_DIR = $oldMetricsDir }
    if ($null -eq $oldFeature) { Remove-Item Env:SPECIFY_FEATURE -ErrorAction SilentlyContinue } else { $env:SPECIFY_FEATURE = $oldFeature }
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

if ($failures -gt 0) { Write-Host "$failures verificaciones fallaron" -ForegroundColor Red; exit 1 }
Write-Host 'Todas las verificaciones pasaron' -ForegroundColor Green


