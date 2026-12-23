#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Funcionalidad = $env:SPECIFY_FEATURE,
    [Parameter(Mandatory)][string]$Factor,
    [Parameter(Mandatory)][string]$Nivel
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'lib-metricas.ps1')
$repo = Get-RepoRoot
if ([string]::IsNullOrWhiteSpace($Funcionalidad)) { $Funcionalidad = Get-CurrentFeature $repo }
if ($Funcionalidad -eq '000-proyecto') { throw 'Indique una funcionalidad valida.' }
$path = Join-Path (Get-DataDir $repo) 'factores-cocomo.csv'
$rows = @(Import-CsvSafe $path)
if ($rows.Count -eq 0) { throw "No hay filas en $path." }
$columns = @($rows[0].PSObject.Properties.Name)
$Factor = $Factor.Trim().ToUpperInvariant()
$Nivel = $Nivel.Trim().ToUpperInvariant()
$model = Get-Content (Join-Path $script:ExtensionRoot 'datos/cocomo-ii-2000.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$table = if ($model.multiplicadores.PSObject.Properties[$Factor]) { $model.multiplicadores } else { $model.multiplicadores_sdd }
if ($Factor -eq '_nota' -or -not $table.PSObject.Properties[$Factor]) { throw "Multiplicador desconocido: $Factor." }
$index = [array]::IndexOf([string[]]$model.niveles, $Nivel)
$values = @($table.$Factor)
if ($index -lt 0 -or $index -ge $values.Count -or $null -eq $values[$index]) { throw "Nivel $Nivel no permitido para $Factor." }
if ($columns -notcontains $Factor -or $columns -notcontains 'fecha_calificacion') { throw 'Faltan columnas requeridas en el CSV.' }
$matches = @($rows | Where-Object { $_.funcionalidad -eq $Funcionalidad })
if ($matches.Count -ne 1) { throw "Se esperaba una fila para $Funcionalidad. Ejecute primero after_specify." }
$matches[0].$Factor = $Nivel
$matches[0].fecha_calificacion = (Get-Date).ToString('dd-MM-yyyy', [Globalization.CultureInfo]::InvariantCulture)
Write-CsvFile $path $rows $columns
Write-Host "Guardado $Factor=$Nivel para $Funcionalidad."
