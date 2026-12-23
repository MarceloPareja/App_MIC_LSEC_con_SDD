

<!-- Extension: metricas -->
<!-- Config: .specify/extensions/metricas/ -->
#Requires -Version 5.1
<#
.SYNOPSIS
    Crea la fila COCOMO II de una funcionalidad a partir de 000-proyecto.
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('crear-fila')]
    [string]$Accion = 'crear-fila',
    [string]$Funcionalidad = $env:SPECIFY_FEATURE
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'lib-metricas.ps1')
$repoRoot = Get-RepoRoot
$dataDir = Get-DataDir $repoRoot
$path = Join-Path $dataDir 'factores-cocomo.csv'
if (-not (Test-Path -LiteralPath $path)) { Write-Warning 'Metricas no inicializadas; no se crea la fila.'; return }
if ([string]::IsNullOrWhiteSpace($Funcionalidad)) { $Funcionalidad = Get-CurrentFeature $repoRoot }
if ([string]::IsNullOrWhiteSpace($Funcionalidad) -or $Funcionalidad -eq '000-proyecto') { Write-Warning 'No se pudo determinar la spec activa.'; return }
$rows = @(Import-CsvSafe $path)
if ($rows.Count -eq 0) { throw "El archivo $path no contiene filas de datos o encabezado valido." }
$columns = @($rows[0].PSObject.Properties.Name)
$required = @('proyecto','funcionalidad','fecha_calificacion','PREC','FLEX','RESL','TEAM','PMAT')
$missing = @($required | Where-Object { $columns -notcontains $_ })
if ($missing.Count -gt 0) { throw "Faltan columnas requeridas: $($missing -join ', ')." }
if (@($rows | Where-Object { $_.funcionalidad -eq $Funcionalidad }).Count -gt 0) { Write-Host "Ya existe una fila para $Funcionalidad; no se modifica."; return }
$projectRow = $rows | Where-Object { $_.funcionalidad -eq '000-proyecto' } | Select-Object -First 1
if (-not $projectRow) { throw "No se encontro la fila 000-proyecto en $path." }
if ([string]::IsNullOrWhiteSpace($projectRow.proyecto)) { throw 'La fila 000-proyecto no tiene nombre de proyecto.' }
$newRow = [ordered]@{}
foreach ($column in $columns) { $newRow[$column] = '' }
$newRow['proyecto'] = $projectRow.proyecto
$newRow['funcionalidad'] = $Funcionalidad
$newRow['fecha_calificacion'] = (Get-Date).ToString('dd-MM-yyyy', [Globalization.CultureInfo]::InvariantCulture)
foreach ($factor in @('PREC','FLEX','RESL','TEAM','PMAT')) { $newRow[$factor] = $projectRow.$factor }
$rows += [pscustomobject]$newRow
Write-CsvFile $path $rows $columns
Write-Host "Creada fila de factores para $Funcionalidad."
