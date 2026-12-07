"""
Mapa ESTILIZADO da Eurásia ocidental e central numa grade de 1° x 1°.
Polígonos desenhados à mão, grosseiros de propósito: servem para pôr mares,
montanhas, desertos e a estepe nos lugares certos, não para fazer cartografia.
"""
import numpy as np
from matplotlib.path import Path as MPath

LON = np.arange(-10, 90) + 0.5      # centros das células (100 colunas)
LAT = np.arange(20, 65) + 0.5       # (45 linhas)
LON2, LAT2 = np.meshgrid(LON, LAT)
PONTOS = np.column_stack([LON2.ravel(), LAT2.ravel()])
KM_POR_CELULA = 90.0                # escala única, estilizada

MARES = {
    "Atlântico e Mar do Norte": [(-10, 20), (-10, 65), (8, 65), (8, 58), (4, 53), (1, 51),
                                 (-2, 48), (-5, 48), (-2, 44), (-9, 43), (-9, 37),
                                 (-6, 36), (-10, 30)],
    "Báltico": [(10, 54), (14, 54), (20, 55), (22, 58), (24, 60), (30, 60), (25, 65),
                (18, 65), (14, 57), (10, 57)],
    "Mediterrâneo": [(-6, 36), (-5, 35), (0, 35), (10, 37), (11, 33), (20, 31), (30, 31),
                     (35, 32), (36, 36), (30, 36.5), (28, 36.5), (27, 38), (26.5, 40.5),
                     (24, 40.5), (23, 38.5), (23.5, 36.5), (21.5, 36.5), (21, 38.5),
                     (20, 40), (19, 42), (13, 45.5), (12, 44), (16, 41), (18, 40),
                     (15.5, 38), (12, 38), (10, 44), (5, 43), (3, 42), (0, 39),
                     (-2, 37)],
    "Mar Negro": [(28, 41.5), (28, 44), (30, 46), (33, 46), (37, 47), (39, 47),
                  (41, 42), (36, 41.5), (32, 41.5)],
    "Cáspio": [(47, 37), (46, 41), (47, 43), (47, 45), (49, 47), (53, 47), (53, 44),
               (51, 40), (54, 37)],
    "Golfo Pérsico e Mar Arábico": [(48, 30), (56, 27), (57, 25), (66, 25), (68, 23),
                                    (70, 21), (72, 20), (48, 20)],
    "Golfo de Bengala": [(86, 20), (87, 21.5), (90, 22.5), (90, 20)],
    "Mar Vermelho": [(33, 28), (35, 28), (43, 20), (38, 20)],
}
MONTANHAS = {
    "Alpes": [(6, 44), (6, 46.5), (10, 47.5), (16, 47.5), (14, 46), (8, 45.5), (7, 44)],
    "Cáucaso": [(37, 44), (40, 44), (48, 41.5), (49, 40.5), (45, 41.5), (40, 43)],
    "Zagros": [(44, 36), (47, 37), (50, 33), (56, 28), (54, 28), (48, 31), (45, 34)],
    "Himalaia e Tibete": [(72, 36), (75, 37), (80, 36), (90, 32), (90, 27), (85, 28),
                          (80, 30), (76, 33), (73, 34)],
    "Pamir e Tian Shan": [(68, 36), (75, 40), (80, 43), (85, 44), (90, 45), (90, 42),
                          (80, 40), (75, 37), (70, 35)],
}
DESERTOS = {
    "Saara": [(-10, 20), (-10, 30), (-6, 32), (10, 32), (20, 30.5), (32, 30.5), (32, 20)],
    "Arábia": [(35, 30), (48, 30), (56, 24), (52, 20), (40, 20)],
    "Taklamakan": [(76, 37), (88, 37), (90, 40), (90, 41), (80, 41), (76, 40)],
    "Karakum": [(54, 37), (62, 36), (64, 40), (58, 42), (54, 40)],
}
# corredor da estepe pôntico-cáspia até o Altai
ESTEPE = [(28, 46), (34, 47), (40, 48), (50, 46), (60, 44), (75, 44), (88, 47),
          (88, 52), (75, 53), (60, 54), (45, 53), (34, 51), (28, 49)]


def _mascara(poligonos):
    m = np.zeros(LON2.size, dtype=bool)
    for pts in poligonos:
        m |= MPath(pts).contains_points(PONTOS)
    return m.reshape(LON2.shape)


TERRA = ~_mascara(MARES.values())
MONTANHA = _mascara(MONTANHAS.values()) & TERRA
DESERTO = _mascara(DESERTOS.values()) & TERRA & ~MONTANHA
ESTEPE_M = _mascara([ESTEPE]) & TERRA & ~MONTANHA & ~DESERTO
NORTE_FLORESTA = (LAT2 > 57) & TERRA


def celula(lon, lat):
    """(linha, coluna) da célula que contém (lon, lat)."""
    return int(np.floor(lat - 20)), int(np.floor(lon + 10))
