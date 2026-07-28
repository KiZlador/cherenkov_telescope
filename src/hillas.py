import numpy as np
import pandas as pd

"""
Модуль для расчета параметров Хилласа из событий и формирования DataFrame.
"""


def calculate_hillas_parameters(event):
    """
    Вычисляет параметры Хилласа для одного события.
    
    Args:
        event (dict): Словарь с данными события.
        
    Returns:
        dict | None: Словарь с параметрами Хилласа (size, xc, yc, width, length, 
                     dist, miss, alpha_deg, phi_deg, elongation, sigma_xx, 
                     sigma_yy, sigma_xy) или None, если событие невалидно 
                     (например, содержит < 3 пикселей или сумма амплитуд <= 0).
    """
    
    pixels = event['pixels']

    if len(pixels) < 3:
        return None

    rows = np.array([p['row'] for p in pixels])
    cols = np.array([p['col'] for p in pixels])
    amps = np.array([p['amplitude'] for p in pixels])

    size = np.sum(amps)

    if size <= 0:
        return None

    xc = np.sum(amps * cols) / size
    yc = np.sum(amps * rows) / size

    dx = cols - xc
    dy = rows - yc

    sigma_xx = np.sum(amps * dx * dx) / size
    sigma_yy = np.sum(amps * dy * dy) / size
    sigma_xy = np.sum(amps * dx * dy) / size

    if sigma_xx <= 0 or sigma_yy <= 0:
        return None

    discriminant = (sigma_xx - sigma_yy) ** 2 + 4 * sigma_xy ** 2
    d = np.sqrt(discriminant)

    width_sq = (sigma_xx + sigma_yy - d) / 2
    length_sq = (sigma_xx + sigma_yy + d) / 2

    if width_sq <= 0 or length_sq <= 0:
        return None

    width = np.sqrt(width_sq)
    length = np.sqrt(length_sq)

    if abs(sigma_xx - sigma_yy) > 1e-10:
        phi = 0.5 * np.arctan2(2 * sigma_xy, sigma_xx - sigma_yy)
    else:
        phi = 0.0

    dist = np.sqrt(xc ** 2 + yc ** 2)

    if dist < 1e-10:
        alpha_deg = 0.0
    else:
        cos_alpha = (-xc * np.cos(phi) - yc * np.sin(phi)) / dist
        cos_alpha = np.clip(cos_alpha, -1.0, 1.0)
        alpha = np.arccos(np.abs(cos_alpha))
        alpha_deg = np.degrees(alpha)

    miss = np.abs(xc * np.sin(phi) - yc * np.cos(phi))

    dens = np.log10(size) / (length * width) if (length * width) > 0 else 0.0

    amps_sorted = np.sort(amps)[::-1]
    if len(amps_sorted) >= 2:
        frac2 = (amps_sorted[0] + amps_sorted[1]) / size
    elif len(amps_sorted) == 1:
        frac2 = amps_sorted[0] / size
    else:
        frac2 = 0.0

    return {
        'size': size,
        'xc': xc,
        'yc': yc,
        'width': width,
        'length': length,
        'dist': dist,
        'miss': miss,
        'alpha_deg': alpha_deg,
        'phi_deg': np.degrees(phi),
        'sigma_xx': sigma_xx,
        'sigma_yy': sigma_yy,
        'sigma_xy': sigma_xy,
        'elongation': length / width if width > 0 else 0,
        'dens': dens,
        'frac2': frac2,
    }


def events_to_hillas_dataframe(gamma_events, prot_events):
    """
    Конвертирует списки событий гамма-квантов и протонов в pandas DataFrame 
    с рассчитанными параметрами Хилласа.
    
    Args:
        gamma_events (list): Список событий гамма-квантов.
        prot_events (list): Список событий протонов.
        
    Returns:
        pd.DataFrame: DataFrame, содержащий параметры Хилласа, метки классов 
                      (particle_type), названия (particle_name), энергию и 
                      количество пикселей.
    """

    rows = []

    for events, label, name in [(gamma_events, 1, 'gamma'), (prot_events, 0, 'proton')]:
        for evt in events:
            params = calculate_hillas_parameters(evt)
            if params is None:
                continue

            params['particle_type'] = label
            params['particle_name'] = name
            params['energy_tev'] = evt['energy']
            params['n_pixels'] = evt['n_pixels']
            params['log_size'] = np.log10(params['size'] + 1)

            rows.append(params)

    return pd.DataFrame(rows)