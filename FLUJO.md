## Primera Etapa - Generar dataset de puntos y frames
```mermaid
flowchart LR
    vd[Videos_LSEC] --> mp[MediaPipe_Holistic]
    mp --> sampling[Extracción de keyframes]
    sampling --> ffill[Forward-fill para completar puntos]
    ffill --> d1[(Dataset de Keyframes y Landmarks)]
```

## Segunda Etapa - Generar dataset aumentado y normalizado

```mermaid
flowchart LR
    d1[(Dataset de Keyframes y Landmarks)]
    d1 --> aug[Procesos de aumentación]
    aug --> norm[Procesos de normalización]
    norm --> d2[(Dataset aumentado y normalizado sin splits definidos)]
```

## Tercera Etapa - Entrenamiento del modelo
```mermaid
    flowchart LR
        d2[(Dataset aumentado y normalizado sin splits definidos)]
        d2 --> folds{{Particionado en k-folds}}
        folds --> mod((Modelo de Clasificación))
        mod --> folds
```