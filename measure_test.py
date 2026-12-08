"""
Script de prueba — medir elementos estructurales con corrección de perspectiva.

Flujo:
  1. Corre el modelo YOLO sobre la imagen y muestra las medidas en píxeles.
  2. Pregunta si se quiere medir en cm. Si sí:
     a) Se abre la imagen y se marcan 4 esquinas de un rectángulo real del
        plano del muro (orden: sup. izq., sup. der., inf. der., inf. izq.).
     b) Se indica qué mide ese rectángulo: un bloque de N ladrillos x M
        hiladas, o medidas directas en cm (puerta, ventana, paño medido).
     c) Con esos 4 puntos se calcula una homografía que "endereza" el plano
        y fija la escala; los contornos de las máscaras se transforman y se
        miden en cm.
  3. Guarda todo en measure_output/<imagen>/.

Uso:
  python measure_test.py foto.jpg --model modelo.pt
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


CLASS_NAMES = [
    'columna', 'viga', 'sobrecimiento',
    'muro_kk', 'muro_pandereta', 'muro_revestido', 'muro_adobe',
]

COLORS_BGR = [
    (214, 120, 42),   # columna
    (122, 175, 27),   # viga
    (186, 85, 211),   # sobrecimiento
    (60, 60, 220),    # muro_kk
    (140, 150, 240),  # muro_pandereta
    (100, 50, 20),    # muro_revestido
    (180, 210, 230),  # muro_adobe
]

REF_COLOR = (0, 255, 0)

# Muro KK o pandereta con confianza < 40 %: se reporta como muro genérico
# (mismo criterio que structures/config.py).
GENERIC_WALL = 'muro_albanileria'
GENERIC_WALL_SOURCES = ('muro_kk', 'muro_pandereta')
GENERIC_WALL_MIN_CONF = 0.40  # por debajo de esto pasa a muro genérico
GENERIC_WALL_COLOR = (160, 160, 160)


def label_of(results, i):
    """Nombre y color de la detección i."""
    cls_id = int(results.boxes.cls[i])
    name = CLASS_NAMES[cls_id]
    if (name in GENERIC_WALL_SOURCES
            and float(results.boxes.conf[i]) < GENERIC_WALL_MIN_CONF):
        return GENERIC_WALL, GENERIC_WALL_COLOR
    return name, COLORS_BGR[cls_id]

# Ladrillo King Kong visto de soga y junta de mortero (cm). Se pueden
# cambiar al momento de medir si la obra usa otras dimensiones.
BRICK_LENGTH = 23.0
BRICK_HEIGHT = 9.0
MORTAR_JOINT = 1.5

CORNERS = ['superior izquierda', 'superior derecha',
           'inferior derecha', 'inferior izquierda']


# ── Entrada por consola ─────────────────────────────────────────────────
def ask(prompt, cast=str, default=None):
    """Pregunta hasta obtener un valor válido; Enter devuelve el default."""
    suffix = f' (Enter = {default})' if default is not None else ''
    while True:
        try:
            answer = input(f'  {prompt}{suffix}: ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit('\n  Cancelado.')
        if not answer and default is not None:
            return default
        try:
            value = cast(answer.replace(',', '.')) if cast is float else cast(answer)
        except ValueError:
            print('    Valor inválido.')
            continue
        if cast in (int, float) and value <= 0:
            print('    Debe ser mayor que 0.')
            continue
        return value


def ask_yes_no(prompt):
    try:
        answer = input(f'  {prompt} [s/n]: ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in ('s', 'si', 'sí', 'y', 'yes')


# ── Dibujo ──────────────────────────────────────────────────────────────
def text_style(img):
    h, w = img.shape[:2]
    scale = max(0.35, (h + w) / 2 * 0.0005)
    thickness = max(1, round((h + w) / 2 * 0.0012))
    return scale, thickness


def draw_label(img, x, y, text, color):
    scale, t = text_style(img)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    x, y = int(x), int(max(y, th + base + 2))
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y), color, -1)
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), t, cv2.LINE_AA)


def mask_overlay(results, alpha=0.35):
    """Imagen original con las máscaras semitransparentes."""
    img = results.orig_img.copy()
    overlay = img.copy()
    for i in range(len(results.boxes)):
        pts = np.array(results.masks.xy[i], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(overlay, [pts], label_of(results, i)[1])
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


# ── Medición en píxeles (sin corrección) ────────────────────────────────
def rotated_rect(polygon):
    """Rectángulo rotado mínimo, con ancho <= alto."""
    pts = np.array(polygon, dtype=np.float32)
    if len(pts) < 3:
        return None
    center, (w, h), angle = cv2.minAreaRect(pts)
    if w > h:
        w, h = h, w
        angle += 90
    return center, (w, h), angle


def measure_px(results):
    rows = []
    for i in range(len(results.boxes)):
        info = rotated_rect(results.masks.xy[i])
        if info is None:
            continue
        center, (w, h), angle = info
        area = cv2.contourArea(np.array(results.masks.xy[i], dtype=np.float32))
        name, color = label_of(results, i)
        rows.append({
            'clase': name,
            'clase_original': CLASS_NAMES[int(results.boxes.cls[i])],
            'confianza': round(float(results.boxes.conf[i]), 3),
            'ancho_px': round(w, 1),
            'alto_px': round(h, 1),
            'area_px': round(area, 1),
            '_rect': (center, (w, h), angle),
            '_color': color,
        })
    return rows


def draw_px(results, rows):
    img = mask_overlay(results)
    _, t = text_style(img)
    for row in rows:
        color = row['_color']
        box = cv2.boxPoints(row['_rect']).astype(int)
        cv2.drawContours(img, [box], 0, color, t, cv2.LINE_AA)
        cx, cy = row['_rect'][0]
        draw_label(img, cx, cy,
                   f'{row["clase"]} {row["ancho_px"]:.0f}x{row["alto_px"]:.0f}px',
                   color)
    return img


# ── Marcado de los 4 puntos ─────────────────────────────────────────────
def pick_points(img_bgr):
    """
    Abre la imagen y deja marcar 4 esquinas. Retorna la lista de puntos
    (x, y) en coordenadas de la imagen original, o None si se cancela.
    """
    import matplotlib
    matplotlib.use('QtAgg')
    import matplotlib.pyplot as plt

    # 'r' se usa para reiniciar; matplotlib lo trae asignado a "vista inicial".
    plt.rcParams['keymap.home'] = ['h', 'home']

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    ax.set_axis_off()
    fig.suptitle('Zoom: o (rectángulo)  ·  p (mover)  ·  h (vista completa)  '
                 '—  desactiva el zoom antes de marcar', fontsize=9)

    state = {'points': [], 'confirmed': False}
    marks, = ax.plot([], [], '+', color='lime', ms=16, mew=1.5)
    outline, = ax.plot([], [], '-', color='lime', lw=1)
    labels = []

    def refresh():
        pts = state['points']
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        marks.set_data(xs, ys)
        if len(pts) == 4:
            outline.set_data(xs + xs[:1], ys + ys[:1])
        else:
            outline.set_data(xs, ys)
        for lbl in labels:
            lbl.remove()
        labels.clear()
        for i, (x, y) in enumerate(pts):
            labels.append(ax.annotate(
                str(i + 1), (x, y), xytext=(7, 7), textcoords='offset points',
                color='lime', fontsize=11, weight='bold'))
        if len(pts) < 4:
            msg = f'Clic {len(pts) + 1}/4: esquina {CORNERS[len(pts)]}'
        else:
            msg = 'Enter = confirmar'
        ax.set_title(f'{msg}    (clic derecho = deshacer, r = reiniciar, '
                     f'Esc = cancelar)', fontsize=11)
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes is not ax:
            return
        toolbar = fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            return
        if event.button == 1 and len(state['points']) < 4:
            state['points'].append((event.xdata, event.ydata))
        elif event.button == 3 and state['points']:
            state['points'].pop()
        refresh()

    def on_key(event):
        if event.key == 'enter' and len(state['points']) == 4:
            state['confirmed'] = True
            plt.close(fig)
        elif event.key == 'r':
            state['points'].clear()
            refresh()
        elif event.key == 'escape':
            plt.close(fig)

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    refresh()
    fig.tight_layout()
    plt.show()

    return state['points'] if state['confirmed'] else None


def valid_quad(points):
    """Los 4 puntos deben formar un cuadrilátero convexo en sentido horario."""
    pts = np.array(points, dtype=np.float32)
    if not cv2.isContourConvex(pts):
        return False
    x, y = pts[:, 0], pts[:, 1]
    signed_area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return signed_area > 0


# ── Referencia ──────────────────────────────────────────────────────────
def ask_reference():
    """Pregunta qué mide el rectángulo marcado. Retorna el dict de referencia."""
    print('\n  ¿Qué marcaste?')
    print('    1. Un bloque de ladrillos (cruces de juntas)')
    print('    2. Un rectángulo de medidas conocidas (puerta, ventana, paño)')
    choice = ask('Opción', int, 1)

    if choice == 2:
        width = ask('Ancho real (cm)', float)
        height = ask('Alto real (cm)', float)
        return {'tipo': 'medidas', 'ancho_cm': width, 'alto_cm': height}

    n_bricks = ask('Ladrillos de largo (en una hilada)', int)
    n_courses = ask('Hiladas de alto', int)
    print(f'\n  Medidas del ladrillo (cm):')
    length = ask('  Largo del ladrillo', float, BRICK_LENGTH)
    height = ask('  Alto del ladrillo ', float, BRICK_HEIGHT)
    joint = ask('  Junta de mortero  ', float, MORTAR_JOINT)
    return {
        'tipo': 'ladrillos',
        'ladrillos': n_bricks, 'hiladas': n_courses,
        'largo_ladrillo': length, 'alto_ladrillo': height, 'junta': joint,
        'ancho_cm': round(n_bricks * (length + joint), 2),
        'alto_cm': round(n_courses * (height + joint), 2),
    }


def describe_reference(ref):
    if ref['tipo'] == 'ladrillos':
        return (f'{ref["ladrillos"]} ladrillos x {ref["hiladas"]} hiladas '
                f'= {ref["ancho_cm"]:.1f} x {ref["alto_cm"]:.1f} cm '
                f'(ladrillo {ref["largo_ladrillo"]}x{ref["alto_ladrillo"]}, '
                f'junta {ref["junta"]})')
    return f'{ref["ancho_cm"]:.1f} x {ref["alto_cm"]:.1f} cm'


def load_reference(path, img_shape):
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            saved = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if saved.get('tamaño_imagen') != list(img_shape[:2]):
        return None
    return saved


def get_reference(img_bgr, ref_path):
    """Puntos + medidas reales, reutilizando la referencia guardada si existe."""
    saved = load_reference(ref_path, img_bgr.shape)
    if saved:
        print(f'\n  Hay una referencia guardada: '
              f'{describe_reference(saved["referencia"])}')
        if ask_yes_no('¿Usarla?'):
            return saved['puntos'], saved['referencia']

    while True:
        print('\n  Se abrirá la imagen. Marca las 4 esquinas en orden:')
        print('    1. superior izquierda  2. superior derecha  '
              '3. inferior derecha  4. inferior izquierda')
        points = pick_points(img_bgr)
        if points is None:
            return None, None
        if valid_quad(points):
            break
        print('\n  AVISO: los puntos no forman un rectángulo válido '
              '(¿orden distinto o esquinas cruzadas?). Vuelve a marcarlos.')

    ref = ask_reference()
    points = [[round(float(x), 2), round(float(y), 2)] for x, y in points]
    with open(ref_path, 'w') as f:
        json.dump({'tamaño_imagen': list(img_bgr.shape[:2]),
                   'puntos': points, 'referencia': ref},
                  f, indent=2, ensure_ascii=False)
    return points, ref


# ── Medición corregida (cm) ─────────────────────────────────────────────
def measure_cm(results, H, ref_point):
    """
    Transforma cada contorno al plano enderezado (unidades = cm) y mide su
    caja: ancho = horizontal, alto = vertical, sobre el plano del muro.
    """
    # Puntos del otro lado de la "línea del horizonte" de la homografía
    # tienen el denominador con signo opuesto: su transformación no tiene
    # sentido físico y se descartan.
    ref_sign = np.sign(H[2] @ [ref_point[0], ref_point[1], 1.0])

    rows, skipped = [], 0
    for i in range(len(results.boxes)):
        poly = np.array(results.masks.xy[i], dtype=np.float64)
        if len(poly) < 3:
            continue
        hom = np.c_[poly, np.ones(len(poly))] @ H.T
        if np.any(np.sign(hom[:, 2]) != ref_sign):
            skipped += 1
            continue
        plane = hom[:, :2] / hom[:, 2:3]
        x0, y0 = plane.min(axis=0)
        x1, y1 = plane.max(axis=0)
        area_cm2 = cv2.contourArea(plane.astype(np.float32))
        name, color = label_of(results, i)
        rows.append({
            'clase': name,
            'clase_original': CLASS_NAMES[int(results.boxes.cls[i])],
            '_color': color,
            'confianza': round(float(results.boxes.conf[i]), 3),
            'ancho_cm': round(x1 - x0, 1),
            'alto_cm': round(y1 - y0, 1),
            'area_m2': round(area_cm2 / 1e4, 3),
            '_box': (x0, y0, x1, y1),
        })
    return rows, skipped


def box_corners(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def draw_cm_original(results, rows, H, points):
    """Foto original: cada caja medida se proyecta de vuelta con perspectiva."""
    img = mask_overlay(results)
    _, t = text_style(img)
    H_inv = np.linalg.inv(H)

    for row in rows:
        color = row['_color']
        quad = cv2.perspectiveTransform(
            box_corners(*row['_box']).reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        cv2.polylines(img, [quad.astype(np.int32)], True, color, t, cv2.LINE_AA)
        x, y = quad[0]
        draw_label(img, x, y,
                   f'{row["clase"]} {row["ancho_cm"]:.0f}x{row["alto_cm"]:.0f}cm',
                   color)

    ref = np.array(points, dtype=np.int32)
    cv2.polylines(img, [ref], True, REF_COLOR, t + 1, cv2.LINE_AA)
    return img


def draw_rectified(results, rows, H, ref, max_side=2000):
    """
    Vista enderezada del plano del muro. Si las hiladas quedan horizontales
    y las columnas verticales, los 4 puntos se marcaron bien.
    """
    boxes = [r['_box'] for r in rows] + [(0, 0, ref['ancho_cm'], ref['alto_cm'])]
    x_min = min(b[0] for b in boxes)
    y_min = min(b[1] for b in boxes)
    x_max = max(b[2] for b in boxes)
    y_max = max(b[3] for b in boxes)

    s = max_side / max(x_max - x_min, y_max - y_min)
    T = np.array([[s, 0, -x_min * s], [0, s, -y_min * s], [0, 0, 1]])
    size = (int((x_max - x_min) * s) + 1, int((y_max - y_min) * s) + 1)
    img = cv2.warpPerspective(mask_overlay(results), T @ H, size)
    _, t = text_style(img)

    def to_px(x, y):
        return int((x - x_min) * s), int((y - y_min) * s)

    for row in rows:
        color = row['_color']
        x0, y0, x1, y1 = row['_box']
        cv2.rectangle(img, to_px(x0, y0), to_px(x1, y1), color, t, cv2.LINE_AA)
        draw_label(img, *to_px(x0, y0),
                   f'{row["clase"]} {row["ancho_cm"]:.0f}x{row["alto_cm"]:.0f}cm',
                   color)

    cv2.rectangle(img, to_px(0, 0), to_px(ref['ancho_cm'], ref['alto_cm']),
                  REF_COLOR, t + 1, cv2.LINE_AA)
    return img


# ── Salida ──────────────────────────────────────────────────────────────
def public(rows):
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')}
                         for r in rows])


def print_table(df, width_col, height_col, unit):
    print('\n' + '=' * 70)
    print(' MEDICIONES')
    print('=' * 70)
    print(df.to_string(index=False))

    print('\n' + '=' * 70)
    print(' RESUMEN POR CLASE')
    print('=' * 70)
    for cls in df['clase'].unique():
        sub = df[df['clase'] == cls]
        print(f'\n  {cls} ({len(sub)} instancias):')
        for title, col in (('Alto ', height_col), ('Ancho', width_col)):
            print(f'    {title} — mín: {sub[col].min():.1f} {unit}, '
                  f'máx: {sub[col].max():.1f} {unit}, '
                  f'prom: {sub[col].mean():.1f} {unit}')


def main():
    parser = argparse.ArgumentParser(
        description='Mide elementos estructurales con corrección de perspectiva')
    parser.add_argument('image', help='Ruta a la imagen')
    parser.add_argument('--model', required=True, help='Ruta al .pt del modelo')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Umbral de confianza (default 0.25)')
    parser.add_argument('--output', default='measure_output',
                        help='Carpeta base de salida (default: measure_output/)')
    args = parser.parse_args()

    if not os.path.isfile(args.image):
        sys.exit(f'No se encontró la imagen: {args.image}')
    if not os.path.isfile(args.model):
        sys.exit(f'No se encontró el modelo: {args.model}')

    print(f'\nModelo  : {args.model}')
    print(f'Imagen  : {args.image}')

    results = YOLO(args.model).predict(args.image, conf=args.conf,
                                       verbose=False)[0]
    if results.masks is None or len(results.boxes) == 0:
        print('\nNo se detectó ningún objeto en la imagen.')
        return
    print(f'Objetos detectados: {len(results.boxes)}')

    img_base = os.path.splitext(os.path.basename(args.image))[0]
    out_dir = os.path.join(args.output, img_base)
    os.makedirs(out_dir, exist_ok=True)

    # ── Píxeles ───────────────────────────────────────────────────
    rows_px = measure_px(results)
    df_px = public(rows_px)
    print_table(df_px, 'ancho_px', 'alto_px', 'px')

    px_img = os.path.join(out_dir, f'{img_base}_medidas_px.jpg')
    px_csv = os.path.join(out_dir, f'{img_base}_medidas_px.csv')
    cv2.imwrite(px_img, draw_px(results, rows_px))
    df_px.to_csv(px_csv, index=False)
    print(f'\n  Guardado: {px_img}')
    print(f'  Guardado: {px_csv}')

    # ── Centímetros ───────────────────────────────────────────────
    print('\n' + '=' * 70)
    if not ask_yes_no('¿Quieres corregir la perspectiva y medir en cm?'):
        print('\n  Listo. Las medidas quedaron en píxeles.')
        return

    ref_path = os.path.join(out_dir, 'referencia.json')
    points, ref = get_reference(results.orig_img, ref_path)
    if points is None:
        print('\n  Cancelado. Las medidas quedaron en píxeles.')
        return

    print(f'\n  Referencia: {describe_reference(ref)}')

    src = np.array(points, dtype=np.float32)
    dst = box_corners(0, 0, ref['ancho_cm'], ref['alto_cm']).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)

    rows_cm, skipped = measure_cm(results, H, points[0])
    if not rows_cm:
        print('\n  No se pudo medir ningún objeto con esta referencia.')
        return

    df_cm = public(rows_cm)
    print_table(df_cm, 'ancho_cm', 'alto_cm', 'cm')
    if skipped:
        print(f'\n  AVISO: {skipped} objeto(s) quedaron fuera del plano de '
              f'referencia y no se midieron.')

    cm_img = os.path.join(out_dir, f'{img_base}_medidas_cm.jpg')
    cm_csv = os.path.join(out_dir, f'{img_base}_medidas_cm.csv')
    rect_img = os.path.join(out_dir, f'{img_base}_enderezada.jpg')
    cv2.imwrite(cm_img, draw_cm_original(results, rows_cm, H, points))
    cv2.imwrite(rect_img, draw_rectified(results, rows_cm, H, ref))
    df_cm.to_csv(cm_csv, index=False)

    print(f'\n  Guardado: {cm_img}')
    print(f'  Guardado: {cm_csv}')
    print(f'  Guardado: {rect_img}')
    print(f'  Guardado: {ref_path}')
    print('\n  Las medidas solo son válidas para los elementos que están en el '
          'mismo plano')
    print('  que el rectángulo de referencia. Revisa la imagen enderezada: '
          'las hiladas')
    print('  deben verse horizontales y las columnas verticales.')


if __name__ == '__main__':
    main()
