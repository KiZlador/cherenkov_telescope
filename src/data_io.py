import struct

"""
Модуль для чтения и парсинга бинарных файлов формата .st2b (CORSIKA/TAIGA).
Содержит константы для размеров заголовков и пикселей, а также функцию чтения.
"""

HEADER_SIZE = 180
PIXEL_SIZE = 28


def read_st2b(path):
    """
    Читает бинарный файл формата .st2b и возвращает список событий.
    
    Args:
        path (str): Путь к бинарному файлу (.st2b).
        
    Returns:
        list[dict]: Список словарей, где каждый словарь представляет одно событие.
            Структура словаря события:
            - 'energy' (float): Энергия первичной частицы (ТэВ).
            - 'particle_type' (float): Тип частицы (1.0 - гамма, 0.0 - протон).
            - 'pixels' (list[dict]): Список сработавших пикселей.
            
    Raises:
        IOError: Если файл поврежден или обрезан (не хватает байт для заголовка/пикселя).
    """
    
    events = []

    with open(path, 'rb') as f:
        while True:
            hdr = f.read(HEADER_SIZE)
            if not hdr:
                break
            if len(hdr) != HEADER_SIZE:
                raise IOError('Broken file: incomplete event header')

            n_run, n_scattering, n_telescope, n_photoelectrons = struct.unpack('<4i', hdr[:16])
            dvals = struct.unpack('<20d', hdr[16:176])
            n_pixels, = struct.unpack('<i', hdr[176:180])

            event = {
                'n_run': n_run,
                'n_scattering': n_scattering,
                'n_telescope': n_telescope,
                'n_photoelectrons': n_photoelectrons,
                'energy': dvals[0],
                'particle_type': dvals[7],
                'n_pixels': n_pixels,
                'pixels': [],
            }

            for _ in range(n_pixels):
                p = f.read(PIXEL_SIZE)
                if len(p) != PIXEL_SIZE:
                    raise IOError('Broken file: incomplete pixel record')

                amplitude, row, col = struct.unpack('<3i', p[:12])
                avg_t, std_t = struct.unpack('<2d', p[12:28])
                event['pixels'].append({
                    'amplitude': amplitude,
                    'row': row,
                    'col': col,
                    'average_time': avg_t,
                    'std_time': std_t,
                })

            events.append(event)

    return events