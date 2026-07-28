import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection

"""
Модуль для работы с гексагональной сеткой камеры телескопа 
и визуализации событий на ней.
"""


def make_hex_grid(radius=13):
    """
    Создает координаты гексагональной сетки для камеры телескопа.
    
    Args:
        radius (int, optional): Радиус сетки в пикселях. По умолчанию 13 
                                (итоговая матрица 27x27).
        
    Returns:
        tuple: (coords, pixel_size)
            - coords (dict): Словарь вида {(row, col): (x, y)} с координатами центров.
            - pixel_size (float): Размер одного пикселя (по умолчанию 0.36).
    """
    coords = {}
    pixel_size = 0.36

    for r in range(-radius, radius + 1):
        for c in range(-radius, radius + 1):
            x = c * pixel_size * 0.866
            y = r * pixel_size * 0.75
            coords[(r, c)] = (x, y)

    return coords, pixel_size


def plot_hex_event(event, ax, title=""):
    """
    Отрисовывает одно событие на гексагональной сетке.
    
    Args:
        event (dict): Словарь с данными события (должен содержать 'pixels' 
                      и 'particle_type').
        ax (matplotlib.axes.Axes): Объект Axes matplotlib для отрисовки.
        title (str, optional): Дополнительный текст для заголовка.
    """
    coords, pix_size = make_hex_grid(radius=13)

    img = np.zeros((27, 27))
    for p in event['pixels']:
        r = p['row'] + 13
        c = p['col'] + 13
        if 0 <= r < 27 and 0 <= c < 27:
            img[r, c] = p['amplitude']

    hexagons = []
    colors = []
    empty_hexagons = []

    for r in range(27):
        for c in range(27):
            amp = img[r, c]
            x, y = coords[(r - 13, c - 13)]

            angles = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
            hex_x = x + pix_size / 2 * np.cos(angles)
            hex_y = y + pix_size / 2 * np.sin(angles)
            hexagon = Polygon(np.column_stack([hex_x, hex_y]), closed=True)

            if amp > 0:
                hexagons.append(hexagon)
                colors.append(amp)
            else:
                empty_hexagons.append(hexagon)

    if empty_hexagons:
        empty_collection = PatchCollection(
            empty_hexagons,
            facecolors='lightgray',
            edgecolors='white',
            linewidths=0.5,
            alpha=0.7
        )
        ax.add_collection(empty_collection)

    if colors:
        colors = np.array(colors)
        vmin = 0
        vmax = np.percentile(colors, 95)

        collection = PatchCollection(
            hexagons, cmap='plasma', alpha=0.9,
            edgecolors='white', linewidths=0.5
        )
        collection.set_array(colors)
        collection.set_clim(vmin, vmax)
        ax.add_collection(collection)
        plt.colorbar(collection, ax=ax, label='Амплитуда (phe)')

    ax.plot(0, 0, 'y*', markersize=20, markeredgecolor='black',
            markeredgewidth=1.5, label='Источник')

    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect('equal')
    ax.set_xlabel('X (градусы)')
    ax.set_ylabel('Y (градусы)')
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.legend(loc='upper right')

    particle = r"$\gamma$-квант" if event['particle_type'] == 1.0 else "протон"
    ax.set_title(f"{particle}\n{title}")