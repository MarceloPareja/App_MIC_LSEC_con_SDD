#Requires -Version 5.1
<#
.SYNOPSIS
    Verifica las instrucciones de inicializacion para configurar los cinco factores de escala.

.DESCRIPTION
    Comprueba que la skill solicita cada factor en secuencia, documenta las opciones permitidas
    y sus valores SF, y que estos coinciden con la tabla de referencia COCOMO II.2000.

.EXAMPLE
    pwsh -File tests/prueba-factores-escala.ps1
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$commandPath = Join-Path $repoRoot 'commands/speckit.metricas.inicializar.md'
$dataPath = Join-Path $repoRoot 'datos/cocomo-ii-2000.json'
$command = Get-Content -LiteralPath $commandPath -Raw -Encoding UTF8
$cocomo = Get-Content -LiteralPath $dataPath -Raw -Encoding UTF8 | ConvertFrom-Json
$failures = 0
$bt = [string][char]96

function Assert-True([bool]$condition, [string]$label) {
    if ($condition) {
        Write-Host "OK     $label" -ForegroundColor Green
    } else {
        Write-Host "FALLA  $label" -ForegroundColor Red
        $script:failures++
    }
}

$factorNames = @('PREC', 'FLEX', 'RESL', 'TEAM', 'PMAT')
$sectionStart = $command.IndexOf('Configurar los cinco factores de escala')
$sectionEnd = $command.IndexOf('califique los multiplicadores de esa', $sectionStart)
Assert-True ($sectionStart -ge 0 -and $sectionEnd -gt $sectionStart) 'seccion de calificacion de factores presente'

if ($sectionStart -ge 0 -and $sectionEnd -gt $sectionStart) {
    $section = $command.Substring($sectionStart, $sectionEnd - $sectionStart)
    Assert-True ($section -match 'una por una' -and $section -match 'espere la respuesta') 'preguntas secuenciales con espera de respuesta'
    Assert-True ($section -match 'vuelva a preguntar por el mismo factor') 'respuesta invalida repite el factor actual'
    Assert-True ($section -match 'resumen antes de continuar') 'confirmacion del resumen de calificaciones'

    $previousIndex = -1
    foreach ($factor in $factorNames) {
        $factorToken = $bt + $factor + $bt
        $index = $section.IndexOf($factorToken)
        Assert-True ($index -gt $previousIndex) "$factor aparece en el orden esperado"
        if ($index -ge 0) { $previousIndex = $index }
    }

    $levels = @('VL', 'L', 'N', 'H', 'VH', 'XH')
    foreach ($factor in $factorNames) {
        $pattern = '\| ' + [regex]::Escape($bt + $factor + $bt) + ' \|([^\r\n]+)'
        $row = [regex]::Match($section, $pattern)
        Assert-True $row.Success "$factor tiene una fila con descripcion y opciones"
        if ($row.Success) {
            $expected = @($cocomo.factores_escala.$factor | ForEach-Object { ([double]$_).ToString('0.00', [Globalization.CultureInfo]::InvariantCulture) })
            foreach ($i in 0..5) {
                $option = $bt + $levels[$i] + $bt + ' ' + $expected[$i]
                Assert-True ($row.Groups[1].Value.Contains($option)) "$factor opcion $($levels[$i]) = $($expected[$i])"
            }
        }
    }

    Assert-True ($section.Contains('fila ' + $bt + '000-proyecto' + $bt)) 'calificaciones asignadas a la fila 000-proyecto'
    Assert-True ($section -match 'no solicite\s+los cinco valores en una sola respuesta') 'no agrupa los cinco valores en una respuesta'
}

if ($failures -gt 0) { Write-Host "$failures verificaciones fallaron" -ForegroundColor Red; exit 1 }
Write-Host 'Todas las verificaciones pasaron' -ForegroundColor Green
