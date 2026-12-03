"""
Hora do relógio da live por OCR (Tesseract), para vídeos novos.

O relógio é desenhado pela live por cima do vídeo, sempre no mesmo canto da
tela (mesmo quando a câmera se mexe). A região e as configurações do Tesseract
são as de scripts/extract_time_frames.py. Lemos alguns quadros espalhados pelo
trecho e ficamos com a diferença (hora do relógio - tempo do vídeo) com que a
maioria das leituras concorda; uma leitura errada isolada não muda nada.

Precisa do pytesseract e do programa Tesseract instalado. Sem eles, a função
devolve None e o descrever_video.py usa --hora-inicial ou o tempo do vídeo.
"""

import re

import cv2
import numpy as np

from cv.video import hms_para_segundos

REGIAO = (27, 664, 107, 694)  # x0, y0, x1, y1 do relógio no quadro 1280x720
CONFIGS = [
    "--psm 8 -c tessedit_char_whitelist=0123456789:",
    "--psm 6 -c tessedit_char_whitelist=0123456789:",
]
HORA = re.compile(r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d")
TOLERANCIA = 10.0  # segundos: duas leituras "concordam" se a diferença delas for menor que isso
DIA = 86400.0


def ler_relogio(quadro):
    """Texto 'hh:mm:ss' lido no relógio do quadro, ou None."""
    import pytesseract

    x0, y0, x1, y1 = REGIAO
    recorte = cv2.resize(quadro[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    for variante in (recorte, cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)):
        for config in CONFIGS:
            m = HORA.search(pytesseract.image_to_string(variante, config=config))
            if m:
                return m.group(0)
    return None


def _distancia(a, b):
    """Distância entre dois horários em segundos, contando a virada da meia-noite."""
    d = abs(a - b) % DIA
    return min(d, DIA - d)


def diferenca_mais_votada(leituras, tolerancia=TOLERANCIA, minimo=3):
    """
    leituras: lista de (t_video em segundos, 'hh:mm:ss' lido no relógio).
    Devolve (hora0, apoio): hora0 = hora do relógio no tempo 0 do vídeo (segundos
    desde 0 h) com que mais leituras concordam, e quantas concordam. hora0 é None
    se menos de `minimo` leituras concordarem.
    """
    difs = [(hms_para_segundos(h) - t) % DIA for t, h in leituras]
    if not difs:
        return None, 0
    centro = max(difs, key=lambda a: sum(_distancia(a, b) <= tolerancia for b in difs))
    grupo = [b for b in difs if _distancia(centro, b) <= tolerancia]
    if len(grupo) < minimo:
        return None, len(grupo)
    # traz cada leitura para perto do centro (sem o salto da meia-noite) antes da mediana
    perto = [centro + ((b - centro + DIA / 2) % DIA - DIA / 2) for b in grupo]
    return float(np.median(perto)) % DIA, len(grupo)


def hora_inicial_por_ocr(leitor, inicio, fim, n=9):
    """
    Lê o relógio em n quadros espalhados entre inicio e fim (segundos do vídeo).
    Devolve (hora0, explicação); hora0 é None quando não deu para ler.
    """
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
    except ImportError:
        return None, "o pytesseract não está instalado"
    except Exception:  # TesseractNotFoundError: o pacote existe, o programa não
        return None, "o programa Tesseract não foi encontrado"
    tempos = np.linspace(inicio, fim, n + 2)[1:-1]
    leituras = []
    for t in tempos:
        quadro = leitor.quadro_em(float(t))
        if quadro is None:
            continue
        texto = ler_relogio(quadro)
        if texto:
            leituras.append((float(t), texto))
    hora0, apoio = diferenca_mais_votada(leituras)
    if hora0 is None:
        return None, f"só {apoio} de {len(tempos)} leituras do relógio concordaram"
    return hora0, f"OCR do relógio da live ({apoio} de {len(tempos)} leituras concordam)"
