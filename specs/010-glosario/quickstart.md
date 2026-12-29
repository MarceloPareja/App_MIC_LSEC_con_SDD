# Guía rápida: `generador_oraciones` (`010-glosario`)

## 1. Instalación local

Desde `App_MIC_LSEC_con_SDD/generador_oraciones/`:

```powershell
pip install -e ".[dev]"
```

(No requiere TensorFlow, OpenCV ni acceso a internet; solo Python 3.11–3.13 y `pydantic`.)

## 2. Validar el diccionario de las 324 glosas

```powershell
python -m generador_oraciones validar-diccionario
```

## 3. Generar una oración desde glosas directas

```powershell
python -m generador_oraciones generar --glosas comprar,cinco,manzana
python -m generador_oraciones generar --glosas el_ano_pasado,hermano,comprar,casa
```

## 4. Generar desde respuestas JSON del modelo entrenado

### Formato `002-modelo-lstm` (`prediction.schema.json`) o `vision_pipeline` (`resultados.json` / JSONL)

```powershell
python -m generador_oraciones generar --entrada predicciones.json
python -m generador_oraciones generar --entrada stream_ventanas.jsonl --modo-ventana --formato movil
```

## 5. Medir rendimiento (Principio IV)

```powershell
python -m generador_oraciones evaluar-rendimiento --repeticiones 200
```

## 6. Ejecutar la suite de pruebas y compilación

```powershell
python -m compileall -q src tests
pytest -v
```
