#Requires -Version 5.1
[CmdletBinding()]
param([string[]]$Respuestas)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'lib-metricas.ps1')
$repo=Get-RepoRoot; $path=Join-Path (Get-DataDir $repo) 'factores-cocomo.csv'
if(-not(Test-Path $path)){throw "No existe $path. Ejecute inicializar.ps1 primero."}
$rows=@(Import-CsvSafe $path); $row=$rows|Where-Object funcionalidad -eq '000-proyecto'|Select-Object -First 1
if(-not $row){throw 'No existe la fila 000-proyecto.'}
$cols=@($rows[0].PSObject.Properties.Name)
$model=Get-Content (Join-Path $script:ExtensionRoot 'datos/cocomo-ii-2000.json') -Raw -Encoding UTF8|ConvertFrom-Json
$items=@(); foreach($name in $model.factores_escala.PSObject.Properties.Name){$items+= [pscustomobject]@{Name=$name;Values=$null;Table=$model.factores_escala}}
foreach($tableName in @('multiplicadores','multiplicadores_sdd')){ $tab=$model.$tableName; foreach($p in $tab.PSObject.Properties){if($p.Name -ne '_nota'){$items += [pscustomobject]@{Name=$p.Name;Values=$null;Table=$tab}}}}
$levels=@($model.niveles); $idx=0
foreach($item in $items){$vals=@($item.Table.($item.Name));$opts=@();for($i=0;$i -lt $levels.Count;$i++){if($null -ne $vals[$i]){$v=([double]$vals[$i]).ToString('0.00',[cultureinfo]::InvariantCulture);$opts+="$($levels[$i])=$v"}}
 while($true){if($Respuestas){if($idx -ge $Respuestas.Count){throw 'No se proporcionaron respuestas para todos los factores.'};$answer=$Respuestas[$idx].Trim().ToUpperInvariant()}else{$answer=(Read-Host "$($item.Name) - opciones: $($opts -join ', ')").Trim().ToUpperInvariant()};$idx++
  if($opts | Where-Object {($_ -split '=')[0] -eq $answer}){$row.($item.Name)=$answer;break};Write-Warning "Valor no valido. Opciones: $($opts -join ', ')"
 }
}
$row.fecha_calificacion=(Get-Date).ToString('dd-MM-yyyy',[cultureinfo]::InvariantCulture)
Write-CsvFile $path $rows $cols
Write-Host 'Factores del proyecto guardados.'
