# Acoustic-Classification-of-Events
El proyecto aborda la organización de audios de origen y el entrenamiento de modelos de visión por computadora aplicados a representaciones tiempo-frecuencia de audio
# Isaund — Módulo de IA para BusTrack

**Isaund** es el módulo de inteligencia artificial desarrollado de forma independiente e integrado dentro de la aplicación **BusTrack** para el mapeo de datasets de audio y la clasificación acústica de eventos mediante aprendizaje profundo.

## Descripción general

El proyecto aborda la organización de audios de origen y el entrenamiento de modelos de visión por computadora aplicados a representaciones tiempo-frecuencia de audio:

1. **Mapeo y organización del dataset:** Agrupa archivos de audio (`.wav`, `.mp3`, `.flac`, `.ogg`) desde directorios de origen (`Enhanced Audio` y `Noises`) hacia clases definidas para el sistema (`normal`, `grito`, `pelea`, `frenada`, `choque`, `vidrio_roto`), excluyendo categorías de ruido ambiental no prioritarias (`gun_shot`, `maling`, `rain`, `thunderstorm`, `wind`).
2. **Extracción de características acústicas:** Convierte las señales de audio a espectrogramas de Mel en escala de decibelios (`librosa`), normaliza los valores, redimensiona las matrices y las apila en 3 canales para su procesamiento.
3. **Entrenamiento con transferencia de aprendizaje:** Utiliza **MobileNetV2** (con pesos preentrenados en ImageNet) junto con capas densas, normalización/regularización y callbacks (`ModelCheckpoint`, `EarlyStopping`) para entrenar clasificadores multiclase.

## Estructura del flujo de trabajo

- **Organización de datos:** Escaneo de carpetas de origen, copia estandarizada hacia la estructura destino en Google Drive y verificación del conteo de archivos por clase.
- **Generador de datos (`AudioEspectrogramGenerator`):** Carga de audio por lotes, división estratificada entre entrenamiento y validación (`train_test_split`), conversión a espectrogramas de Mel y codificación categórica de etiquetas.
- **Entrenamiento y evaluación:** Configuración de GPU en Google Colab, entrenamiento con `MobileNetV2`, guardado de checkpoints/modelos y generación de gráficas de precisión y pérdida.

## Tecnologías utilizadas

- **Lenguaje:** Python
- **Deep Learning:** TensorFlow / Keras (`MobileNetV2`)
- **Audio y procesamiento:** `librosa`, `scikit-image`, `numpy`, `scikit-learn`
- **Visualización y entorno:** `matplotlib`, Google Colab

## Relación con BusTrack

**Isaund** funciona como el componente de inteligencia acústica asociado a la plataforma completa **BusTrack**, manteniendo separado el desarrollo del modelo y su pipeline de datos respecto al resto de la aplicación.
