# Guía de Validación Rápida: `augmentation_tester`

**Funcionalidad**: `014-augmentation-tester`  
**Componente**: `002-modelo-lstm`

## Prerrequisitos

Ejecutar desde la carpeta `002-modelo-lstm/` con el entorno virtual del paquete activo:

```powershell
cd 002-modelo-lstm
.\.venv\Scripts\Activate.ps1
```

## Escenario 1: Ejecución sobre un video de `dataset_out` (modo directo)

```powershell
modelo-lstm augmentation-tester `
  --frames-dir ..\dataset_out\<subset>\<clase>\<variante>\frames `
  --keypoints ..\dataset_out\<subset>\<clase>\<variante>\keypoints.json `
  --seed 42
```

**Resultados esperados**:
- Código de salida `0`.
- Carpeta de salida creada bajo `002-modelo-lstm/out/augmentation_tester/<sample_id>/` (ignorada por Git).
- Archivos presentes:
  - `original_frame.png` y `original_comparacion.png` (lado a lado).
  - `rotacion_ligera_frame.png` + `rotacion_ligera_comparacion.png`.
  - `traslacion_frame.png` + `traslacion_comparacion.png`.
  - `escala_frame.png` + `escala_comparacion.png`.
  - `ruido_gaussiano_frame.png` + `ruido_gaussiano_comparacion.png`.
  - `cambio_contraste_frame.png` (**sin** `cambio_contraste_comparacion.png` ni `cambio_contraste_keypoints.png`).
  - `resumen_aumentacion.json` válido frente a [resumen_augmentation_tester.schema.json](file:///c:/Users/marpa/Documents/App_MIC_LSEC_con_SDD/specs/014-augmentation-tester/contracts/resumen_augmentation_tester.schema.json).

## Escenario 2: Ejecución por catálogo (`dataset_out` + `sample_id`)

```powershell
python -m modelo_lstm.augmentation_tester `
  --dataset-root ..\dataset_out `
  --sample-id <sample_id> `
  --config configs\train.json `
  --seed 42
```

**Resultados esperados**:
- Selecciona automáticamente el mismo frame de mayor confianza y genera las mismas variantes que en el Escenario 1.

## Escenario 3: Validación automatizada (pruebas unitarias, contrato y regresión)

```powershell
pytest tests/test_augmentation_tester.py tests/test_aumentacion.py tests/test_cli.py tests/test_contracts.py
python -m compileall -q src tests
```

**Verificaciones clave cubiertas por la suite**:
1. Selección determinista del frame con mayor confianza sobre los 83 puntos LSEC y desempate por menor `frame_index`.
2. Reutilización exacta del registro `REGISTRO_TECNICAS` de `aumentacion.py` (incluyendo prueba con técnica sintética nueva de tipo `solo_keypoints` y `solo_imagen` registrada dinámicamente, demostrando que `augmentation_tester` la consume sin cambios en su código).
3. Ausencia estricta de plots de keypoints para técnicas `solo_imagen`.
4. Reproducibilidad idéntica con la misma semilla.
5. Validación de errores recuperables en español (modos mezclados, rutas inexistentes, `sample_id` desconocido, JSON corrupto) sin salidas parciales.
6. Regresión de `test_aumentacion.py` intacta tras la refactorización al registro unificado.
