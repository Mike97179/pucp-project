"""
Configuración central — rutas, hiperparámetros y nombres de clase.

Todo lo que solía estar duplicado en la sección 1 de cada script 01/02/03
ahora vive aquí una sola vez.

Los identificadores están en inglés; todo lo impreso al usuario está en
español, que es el idioma de trabajo del proyecto.
"""

import os
import yaml


# ------------------------------------------------------------------
# Entorno y rutas
# ------------------------------------------------------------------
IN_COLAB  = 'COLAB_GPU' in os.environ or 'google.colab' in str(os.environ)
BASE_PATH = '/content' if IN_COLAB else os.getcwd()

DATASET_PATH  = os.path.join(BASE_PATH, 'dataset')
IMG_DIR       = os.path.join(DATASET_PATH, 'images')
LBL_DIR       = os.path.join(DATASET_PATH, 'labels')
YAML_PATH     = os.path.join(DATASET_PATH, 'data.yaml')

TRAIN_TXT     = os.path.join(DATASET_PATH, 'train.txt')
VAL_TXT       = os.path.join(DATASET_PATH, 'val.txt')
TEST_TXT      = os.path.join(DATASET_PATH, 'test.txt')
BENCHMARK_TXT = os.path.join(DATASET_PATH, 'benchmark.txt')

MODELS_DIR    = os.path.join(BASE_PATH, 'models')
MODELS_CSV    = os.path.join(MODELS_DIR, 'models.csv')
ARCHIVE_DIR   = os.path.join(MODELS_DIR, 'archive')

BENCHMARK_OUTPUT = os.path.join(BASE_PATH, 'benchmark_results')
MATRICES_OUTPUT  = os.path.join(BASE_PATH, 'confusion_matrices')

ANALYZE_INPUT    = os.path.join(BASE_PATH, 'analyze', 'input')
ANALYZE_OUTPUT   = os.path.join(BASE_PATH, 'analyze', 'output')

IMG_EXTENSIONS = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif', '*.tiff')


# ------------------------------------------------------------------
# Hiperparámetros por defecto
# ------------------------------------------------------------------
_SEED_FILE  = os.path.join(DATASET_PATH, 'split_seed.txt')
_DEFAULT_SEED = 42

def _read_seed():
    if os.path.isfile(_SEED_FILE):
        try:
            return int(open(_SEED_FILE).read().strip())
        except (ValueError, OSError):
            pass
    return _DEFAULT_SEED

SEED = _read_seed()


def save_seed(seed):
    with open(_SEED_FILE, 'w') as f:
        f.write(str(seed))
IMGSZ       = 640
BATCH       = 8
EPOCHS      = 70
PATIENCE    = 20
WORKERS     = 2
DEVICE      = 0

# AdamW se fija explícitamente: con optimizer='auto' Ultralytics ignora
# el lr0 que le pasamos. Eso invalidó las corridas lr_0.001 / lr_0.01 / lr_0.02.
OPTIMIZER   = 'AdamW'
LR0         = 0.002          # ganador del barrido de learning rate
COS_LR      = True

BASE_MODEL  = 'yolov8n-seg.pt'
SPLIT_RATIO = (0.70, 0.20, 0.10)


# ------------------------------------------------------------------
# Clases
# ------------------------------------------------------------------
def load_class_names(yaml_path=YAML_PATH):
    """
    Lee los nombres de clase desde data.yaml.

    Se leen del yaml en vez de estar hardcodeados para que el mapeo
    ID -> clase nunca se desincronice si el orden cambia.
    """
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    names = data.get('names')
    if isinstance(names, dict):
        return [names[i] for i in sorted(names.keys())]
    return list(names)


# Colores por clase, alineados con CVAT (orden de data.yaml).
# BGR para OpenCV, hex para matplotlib.
CLASS_COLORS_BGR = [
    (214, 120, 42),   # columna       — azul
    (122, 175, 27),   # viga           — verde
    (186, 85, 211),   # sobrecimiento  — morado
    (60, 60, 220),    # muro_kk        — rojo
    (140, 150, 240),  # muro_pandereta — salmón
    (100, 50, 20),    # muro_revestido — azul oscuro
    (180, 210, 230),  # muro_adobe     — beige
]

CLASS_COLORS_HEX = [
    '#2a78d6',   # columna
    '#1baf7a',   # viga
    '#ba55d3',   # sobrecimiento
    '#dc3c3c',   # muro_kk
    '#f09688',   # muro_pandereta
    '#14325a',   # muro_revestido
    '#e6d2b4',   # muro_adobe
]


# Muro KK o pandereta con confianza baja: a veces ni a simple vista se
# distinguen, así que en las predicciones se reportan como muro genérico.
# Solo afecta a lo que se muestra (predict, analyze); las métricas y el
# benchmark siguen con las 7 clases de las etiquetas.
# Sin ñ: las fuentes de OpenCV no la dibujan.
GENERIC_WALL           = 'muro_albanileria'
GENERIC_WALL_SOURCES   = ('muro_kk', 'muro_pandereta')
GENERIC_WALL_MIN_CONF  = 0.40   # por debajo de esto pasa a muro genérico
GENERIC_WALL_COLOR_BGR = (160, 160, 160)   # gris


def output_class_names(class_names):
    """Clases que pueden aparecer en las predicciones mostradas."""
    return list(class_names) + [GENERIC_WALL]


def prediction_label(cls_id, conf, class_names):
    """Nombre y color con que se muestra una predicción."""
    name = class_names[cls_id]
    if name in GENERIC_WALL_SOURCES and conf < GENERIC_WALL_MIN_CONF:
        return GENERIC_WALL, GENERIC_WALL_COLOR_BGR
    return name, CLASS_COLORS_BGR[cls_id]


def count_detections(result, class_names):
    """
    Conteo por clase de un resultado de YOLO, en dos versiones.

    Retorna (original, adjusted): `original` usa la clase que predijo el
    modelo; `adjusted` aplica la regla de muro genérico.  Ambos dicts tienen
    las mismas claves (output_class_names) para que los CSV sean comparables.
    """
    names    = output_class_names(class_names)
    original = {n: 0 for n in names}
    adjusted = {n: 0 for n in names}
    if result.boxes is not None and len(result.boxes) > 0:
        for cls_id, conf in zip(result.boxes.cls.tolist(),
                                result.boxes.conf.tolist()):
            cls_id = int(cls_id)
            original[class_names[cls_id]] += 1
            adjusted[prediction_label(cls_id, conf, class_names)[0]] += 1
    return original, adjusted


def matrix_labels(names):
    """Nombres de clase más la fila/columna extra 'fondo' que agrega Ultralytics."""
    return list(names) + ['fondo']