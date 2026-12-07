"""
Ocupação das vagas ao longo do vídeo e eventos de chegada e saída.

Para cada amostra (um quadro a cada `passo` segundos, padrão 10 s):
  1. detecta as caudas e a vaga de cada uma (vagas/ocupacao.py);
  2. classifica a companhia de cada cauda pela cor (classificacao/hsv_knn.py).

Depois, para cada vaga, dois filtros transformam a sequência ruidosa de
observações (vista ocupada ou não em cada amostra) em estados confiáveis:
  - mediana móvel (janela de ~50 s): apaga erros isolados de uma ou duas amostras;
  - histerese: a vaga só muda de estado quando a nova situação dura pelo menos
    `confirmar_chegada` (padrão 3 min) ou `confirmar_saida` (2 min) segundos
    seguidos. Assim um avião que só passa taxiando na frente da vaga (por
    exemplo, saindo de uma vaga vizinha depois do pushback) não vira chegada.
O instante do evento é o da primeira amostra da situação confirmada. A companhia
de cada ocupação é a mais votada entre as amostras em que a cauda foi vista; se
a companhia muda de forma consistente no meio de uma ocupação (vários minutos de
uma e depois vários de outra), ela é dividida em duas (saída + chegada).

Rode a partir da raiz do repositório:

    python -m vagas.eventos --video video1BQ --inicio 01:34:00 --fim 03:34:00
    python -m vagas.eventos --video 30-07                (vídeo inteiro, ~12 h)
    python -m vagas.eventos --video 30-07 --reusar --ajustar
    python -m vagas.eventos --ajustar-recorte
    python -m vagas.eventos --resumo                     (todos os vídeos já processados)

Saídas em experiments/eventos/ (<video> é o nome curto, ex.: 30-07-26, video1BQ):
    observacoes_<video>.json    o que foi visto em cada amostra (o --reusar lê daqui)
    ocupacao_<video>.csv        visto e filtrado, por vaga e amostra
    eventos_<video>.csv         uma linha por ocupação: vaga, companhia, chegada, saída
    linha_do_tempo_<video>.png  figura das ocupações
    comparacao_<video>.png      detecção x gabarito no trecho anotado, se houver gabarito
    avaliacao_<video>.json      números da comparação com o gabarito

O gabarito é anotacoes/ocupacao_<nome do vídeo>.json, feito com
vagas/anotar_ocupacao.py.

--reusar     não lê o vídeo: refaz filtros, eventos e avaliação a partir das
             observações salvas (com --inicio/--fim, usa só esse trecho).
--marcar-overlays  só lê os quadros das amostras já salvas e marca como
             "encoberta" a vaga escondida por um overlay que aparece e some
             (vagas/overlays.py); aceita --inicio/--fim para fazer em pedaços.
--juntar     junta o trecho processado às observações já salvas do vídeo, para
             processar um vídeo longo em pedaços (ex.: 00:00:00-03:00:00, depois
             03:00:10-06:00:00...).
--ajustar    escolhe a janela da mediana e a histerese que dão o melhor F1 de
             eventos contra o gabarito deste vídeo e salva em
             config/parametros_eventos.json. Ajuste no 30-07 (vídeo de treino)
             e só avalie no video1BQ (teste).
--ajustar-recorte  escolhe como classificar a companhia da mancha detectada
             (margem do recorte e com que exemplos treinar o k-NN), pelo acerto
             nos quadros anotados de validação (14/08); mostra também o teste.
"""

import argparse
import csv
import itertools
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # permite rodar também com "python vagas/eventos.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from classificacao import hsv_knn
from cv.video import LeitorVideo, ler_imagem, segundos_para_hms, hms_para_segundos
from geometria.registro import obter_deslocamento
from vagas import regioes, ancoras as anc, ocupacao, overlays
from vagas.definir_regioes import encontrar_video

RAIZ = Path(__file__).resolve().parents[1]
PASTA_SAIDA = RAIZ / "experiments" / "eventos"
PASTA_ANOTACOES = RAIZ / "anotacoes"
CSV_IMAGENS = RAIZ / "data" / "metadata" / "images_v1.csv"
CAMINHO_PARAMETROS = RAIZ / "config" / "parametros_eventos.json"
CAMINHO_KNN_DETECCOES = RAIZ / "config" / "hsv_knn_deteccoes.npz"

PARAMETROS_PADRAO = {
    "passo": 10.0,               # segundos entre amostras
    "janela_mediana": 50.0,      # segundos da mediana móvel (0 desliga)
    "confirmar_chegada": 180.0,  # segundos seguidos vendo a cauda para confirmar a chegada
    "confirmar_saida": 120.0,    # segundos seguidos sem a cauda para confirmar a saída
    "expansao": 0.0,             # margem em volta da mancha antes de classificar (fração do tamanho)
    "modelo_cia": "recortes",    # k-NN treinado com: recortes | deteccoes | ambos (--ajustar-recorte)
}
TOLERANCIA = 180.0  # segundos: diferença máxima para casar um evento detectado com um do gabarito
ENCOBERTA = "encoberta"  # nas observações: vaga escondida por um overlay naquela amostra (vagas/overlays.py)

COMPANHIAS = ["gol", "latam", "azul", "outra"]
# Cores validadas para daltonismo (todos os pares); "outra" fica em cinza neutro.
CORES = {"gol": "#f47230", "latam": "#00b894", "azul": "#257de0", "outra": "#6b6b6b", "?": "#b0b0b0"}
COR_TEXTO = {"gol": "#191919", "latam": "#191919", "azul": "#ffffff", "outra": "#ffffff", "?": "#191919"}


# ============================================================
# PARÂMETROS E NOMES
# ============================================================

def carregar_parametros():
    p = dict(PARAMETROS_PADRAO)
    if CAMINHO_PARAMETROS.exists():
        p.update(json.loads(CAMINHO_PARAMETROS.read_text(encoding="utf-8")))
    return p


def salvar_parametros(novos):
    atuais = {}
    if CAMINHO_PARAMETROS.exists():
        atuais = json.loads(CAMINHO_PARAMETROS.read_text(encoding="utf-8"))
    atuais.update(novos)
    CAMINHO_PARAMETROS.parent.mkdir(parents=True, exist_ok=True)
    CAMINHO_PARAMETROS.write_text(json.dumps(atuais, ensure_ascii=False, indent=1), encoding="utf-8")


def nome_curto(nome_video):
    """'YTDown.com_YouTube_30-07-26-CGH-2-...' -> '30-07-26'; 'video1BQ.mp4' -> 'video1BQ'."""
    stem = Path(nome_video).stem
    m = re.search(r"_(\d{2}-\d{2}-\d{2})-CGH", stem)
    if m:
        return m.group(1)
    m = re.search(r"_Media_(.+)_\d{3}_\d+p$", stem)
    return m.group(1) if m else stem


def hora_inicial_do_video(nome_video):
    """
    Hora do relógio (segundos desde 0 h) no início do vídeo, pela leitura do
    relógio da live feita pelo Eduardo (OCR) nas imagens anotadas. None se não houver.
    """
    if not CSV_IMAGENS.exists():
        return None
    stem = Path(nome_video).stem
    difs = []
    with open(CSV_IMAGENS, encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            if linha["source_video"] == stem and linha["clock_time"]:
                difs.append((hms_para_segundos(linha["clock_time"])
                             - hms_para_segundos(linha["timestamp_video"])) % 86400)
    return float(statistics.median(difs)) if difs else None


def relogio(t, hora0):
    """Tempo do vídeo -> 'hh:mm:ss' do relógio (ou do vídeo, se não souber a hora)."""
    if t is None:
        return ""
    return segundos_para_hms((t + (hora0 or 0)) % 86400)


# ============================================================
# 1 e 2. OBSERVAÇÃO DE CADA AMOSTRA
# ============================================================

def recorte_da_cauda(quadro, caixa, expansao):
    """Recorte da caixa (x0, y0, x1, y1 inclusivos) com uma margem proporcional ao tamanho."""
    x0, y0, x1, y1 = [int(round(v)) for v in caixa]
    mx = int(round(expansao * (x1 - x0 + 1)))
    my = int(round(expansao * (y1 - y0 + 1)))
    altura, largura = quadro.shape[:2]
    return quadro[max(y0 - my, 0):min(y1 + my + 1, altura), max(x0 - mx, 0):min(x1 + mx + 1, largura)]


class Observador:
    """Detector de caudas + classificador de companhia, já alinhados a um vídeo."""

    def __init__(self, leitor, cfg=None, quadro_ref=None, expansao=None):
        cfg = cfg or regioes.carregar()
        if quadro_ref is None:
            quadro_ref = ler_imagem(RAIZ / cfg["referencia"]["imagem"])
        self.ids = [v["id"] for v in cfg["vagas"]]
        self.dx, self.dy, self.pico = obter_deslocamento(leitor, quadro_ref, cfg)
        self.cfg = regioes.deslocar_configuracao(cfg, self.dx, self.dy)
        ancoras = anc.deslocar_ancoras(anc.carregar_ancoras(), self.dx, self.dy)
        self.detector = ocupacao.Detector(self.cfg, ancoras, ocupacao.carregar_modelo(),
                                          ocupacao.carregar_parametros(),
                                          (leitor.altura, leitor.largura, 3))
        p = carregar_parametros()
        self.knn_x, self.knn_y, self.knn_k = carregar_classificador(p)
        self.expansao = p["expansao"] if expansao is None else expansao
        self.modelo_cia = p.get("modelo_cia", "recortes")
        self.verificador = overlays.Verificador(self.cfg, (leitor.altura, leitor.largura, 3))

    def encobertas(self, quadro):
        """Vagas escondidas neste quadro por um overlay que aparece e some (ex.: banner)."""
        return self.verificador.encobertas(quadro)

    def observar(self, quadro):
        """Caudas detectadas no quadro, cada uma com 'vaga' (ou None) e 'companhia'."""
        caudas = self.detector.detectar(quadro)
        if caudas:
            x = np.array([hsv_knn.caracteristica(recorte_da_cauda(quadro, c["caixa"], self.expansao))
                          for c in caudas])
            for c, k in zip(caudas, hsv_knn.classificar(self.knn_x, self.knn_y, x, self.knn_k)):
                c["companhia"] = hsv_knn.NOMES[hsv_knn.CLASSES[k]]
        return caudas


def observar_video(video, inicio, fim, passo, progresso=True):
    """Roda o Observador em um quadro a cada `passo` segundos entre inicio e fim."""
    leitor = LeitorVideo(video)
    obs = Observador(leitor)
    fim = min(fim, leitor.duracao - 1.0)
    if progresso:
        print(f"Alinhamento com a referência: dx={obs.dx:.1f} dy={obs.dy:.1f} (confiança {obs.pico:.2f})")
    tempos, vistos = [], {v: [] for v in obs.ids}
    n, t0 = 0, time.perf_counter()
    try:
        while inicio + n * passo <= fim + 1e-6:
            t = inicio + n * passo
            quadro = leitor.quadro_em(t)
            if quadro is None:
                break
            por_vaga = {c["vaga"]: c["companhia"] for c in obs.observar(quadro) if c["vaga"]}
            ocultas = obs.encobertas(quadro)
            tempos.append(t)
            for v in obs.ids:
                vistos[v].append(ENCOBERTA if v in ocultas else por_vaga.get(v, ""))
            n += 1
            if progresso and n % 60 == 0:
                decorrido = time.perf_counter() - t0
                faltam = (fim - t) / passo * decorrido / n
                print(f"  {segundos_para_hms(t)}  {n} amostras, {decorrido / n:.2f} s por amostra, "
                      f"faltam ~{faltam / 60:.0f} min", flush=True)
    finally:
        leitor.fechar()
    return {"video": Path(video).name, "inicio": inicio, "fim": fim, "passo": passo,
            "expansao": obs.expansao, "modelo_cia": obs.modelo_cia,
            "deslocamento": [obs.dx, obs.dy, obs.pico],
            "hora0": hora_inicial_do_video(Path(video).name), "ids": obs.ids,
            "tempos": tempos, "vistos": vistos,
            "segundos_por_amostra": (time.perf_counter() - t0) / max(n, 1)}


def caminho_observacoes(nome_video):
    return PASTA_SAIDA / f"observacoes_{nome_curto(nome_video)}.json"


def salvar_observacoes(obs, juntar=False):
    """
    Salva as observações. Com juntar=True, junta com as já salvas deste vídeo
    (mesmo passo e mesma margem), para processar um vídeo longo em pedaços.
    """
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    caminho = caminho_observacoes(obs["video"])
    if juntar and caminho.exists():
        antigo = json.loads(caminho.read_text(encoding="utf-8"))
        if antigo["passo"] != obs["passo"] or antigo["expansao"] != obs["expansao"]:
            raise SystemExit("As observações salvas usam outro passo ou outra margem; não dá para juntar.")
        por_t = {round(t, 3): {v: antigo["vistos"][v][i] for v in antigo["ids"]}
                 for i, t in enumerate(antigo["tempos"])}
        por_t.update({round(t, 3): {v: obs["vistos"][v][i] for v in obs["ids"]}
                      for i, t in enumerate(obs["tempos"])})
        tempos = sorted(por_t)
        obs = {**obs, "tempos": tempos, "inicio": tempos[0], "fim": tempos[-1],
               "vistos": {v: [por_t[t][v] for t in tempos] for v in obs["ids"]}}
    caminho.write_text(json.dumps(obs, ensure_ascii=False), encoding="utf-8")
    return caminho, obs


def carregar_observacoes(nome_video):
    caminho = caminho_observacoes(nome_video)
    if not caminho.exists():
        raise SystemExit(f"Não há observações salvas em {caminho.relative_to(RAIZ)}. "
                         "Rode python -m vagas.eventos sem --reusar antes.")
    return json.loads(caminho.read_text(encoding="utf-8"))


def recortar_trecho(obs, ocupacoes, estados, inicio=None, fim=None):
    """
    Restringe observações, estados e ocupações a um trecho [inicio, fim].
    Use DEPOIS de filtrar tudo o que foi observado: assim os filtros têm o
    contexto de antes e de depois do trecho (sem efeito de borda no corte).
    Chegadas antes do trecho e saídas depois dele viram None.
    """
    if inicio is None and fim is None:
        return obs, ocupacoes, estados
    a = obs["tempos"][0] if inicio is None else inicio
    b = obs["tempos"][-1] if fim is None else fim
    indices = [i for i, t in enumerate(obs["tempos"]) if a - 1e-6 <= t <= b + 1e-6]
    if not indices:
        raise SystemExit("As observações salvas não cobrem esse trecho.")
    i0, i1 = indices[0], indices[-1] + 1
    t_a, t_b = obs["tempos"][i0], obs["tempos"][i1 - 1]
    novo = {**obs, "tempos": obs["tempos"][i0:i1], "inicio": t_a, "fim": t_b,
            "vistos": {v: lista[i0:i1] for v, lista in obs["vistos"].items()}}
    novos_estados = {v: lista[i0:i1] for v, lista in estados.items()}
    novas = []
    for o in ocupacoes:
        if o["fim_s"] <= t_a + 1e-6 or o["inicio_s"] > t_b + 1e-6:
            continue
        o = dict(o)
        if o["chegada_s"] is not None and o["chegada_s"] < t_a - 1e-6:
            o["chegada_s"] = None
        if o["saida_s"] is not None and o["saida_s"] > t_b + 1e-6:
            o["saida_s"] = None
        o["inicio_s"], o["fim_s"] = max(o["inicio_s"], t_a), min(o["fim_s"], t_b + obs["passo"])
        novas.append(o)
    return novo, novas, novos_estados


# ============================================================
# 3. FILTROS NO TEMPO E EVENTOS
# ============================================================

def mediana_movel(binario, janela):
    """Mediana de uma sequência booleana numa janela ímpar centrada (bordas repetidas)."""
    binario = np.asarray(binario, dtype=bool)
    if janela <= 1 or len(binario) == 0:
        return binario.copy()
    r = janela // 2
    x = np.pad(binario.astype(np.int32), r, mode="edge")
    soma = np.convolve(x, np.ones(janela, dtype=np.int32), mode="valid")
    return soma > r          # maioria dos `janela` valores


def sequencias(binario):
    """Trechos de valores iguais: lista de (valor, inicio, fim) com fim exclusivo."""
    binario = np.asarray(binario, dtype=bool)
    if len(binario) == 0:
        return []
    quebras = np.flatnonzero(np.diff(binario.astype(np.int8))) + 1
    inicios = np.concatenate([[0], quebras])
    fins = np.concatenate([quebras, [len(binario)]])
    return [(bool(binario[a]), int(a), int(b)) for a, b in zip(inicios, fins)]


def histerese(binario, k_chegada, k_saida):
    """
    Um trecho de valores iguais só muda o estado da vaga se durar pelo menos
    k_chegada amostras (ocupada) ou k_saida amostras (vazia); os mais curtos ficam
    com o estado atual. A mudança vale desde a primeira amostra do trecho.
    Sem nada antes do início, o estado inicial é o do primeiro trecho com pelo
    menos min(k_chegada, k_saida) amostras.
    """
    trechos = sequencias(binario)
    filtrado = np.zeros(len(binario), dtype=bool)
    if not trechos:
        return filtrado

    def longo(valor, a, b):
        return (b - a) >= (k_chegada if valor else k_saida)

    k_min = min(k_chegada, k_saida)
    primeiro = next((v for v, a, b in trechos if b - a >= k_min), None)
    estado = primeiro if primeiro is not None else bool(np.mean(binario) > 0.5)
    for valor, a, b in trechos:
        if valor != estado and longo(valor, a, b):
            estado = valor
        filtrado[a:b] = estado
    return filtrado


def amostras(segundos, passo):
    return max(1, int(round(segundos / passo)))


def preencher_encobertas(vistos):
    """
    Amostra encoberta por um overlay não é observação: repete a última amostra
    observada (no começo da sequência, a primeira observada depois dela).
    Assim os filtros simplesmente mantêm o estado enquanto o overlay está na tela.
    """
    saida = list(vistos)
    ultimo = next((c for c in saida if c != ENCOBERTA), "")
    for i, c in enumerate(saida):
        if c == ENCOBERTA:
            saida[i] = ultimo
        else:
            ultimo = c
    return saida


def trocas_de_companhia(vistos, a, b, k_min, pureza=0.7):
    """
    Índices em que a ocupação [a, b) deve ser dividida porque a companhia mudou
    sem a vaga ficar vazia (um avião saiu e outro entrou entre duas amostras, ou
    a cauda de um vizinho passou a ser vista no lugar). Divide em s quando os dois
    lados têm pelo menos k_min amostras, companhias majoritárias diferentes e
    cada lado é "puro" (a majoritária é >= `pureza` das amostras vistas).
    Recursivo, para mais de uma troca.
    """
    if b - a < 2 * k_min:
        return []
    rotulos = vistos[a:b]
    cias = sorted({c for c in rotulos if c and c != ENCOBERTA})
    if len(cias) < 2:
        return []
    # contagens acumuladas: acum[c][i] = quantas vezes c foi vista em rotulos[:i]
    acum = {c: np.concatenate([[0], np.cumsum([r == c for r in rotulos])]) for c in cias}
    total = len(rotulos)
    melhor = None
    for s in range(k_min, total - k_min + 1):
        esq = {c: acum[c][s] for c in cias}
        dir_ = {c: acum[c][total] - acum[c][s] for c in cias}
        n_esq, n_dir = sum(esq.values()), sum(dir_.values())
        if n_esq < k_min // 2 or n_dir < k_min // 2:
            continue
        c_esq, c_dir = max(esq, key=esq.get), max(dir_, key=dir_.get)
        p_esq, p_dir = esq[c_esq] / n_esq, dir_[c_dir] / n_dir
        if c_esq != c_dir and p_esq >= pureza and p_dir >= pureza:
            nota = (esq[c_esq] + dir_[c_dir]) / (n_esq + n_dir)
            if melhor is None or nota > melhor[0]:
                melhor = (nota, s)
    if melhor is None:
        return []
    s = a + melhor[1]
    return trocas_de_companhia(vistos, a, s, k_min, pureza) + [s] + trocas_de_companhia(vistos, s, b, k_min, pureza)


def extrair_eventos(obs, p):
    """
    Devolve (ocupacoes, estados).
    ocupacoes: uma por avião estacionado, com vaga, companhia, chegada_s e saida_s
               (None quando já estava ocupada no início ou continua no fim).
    estados:   {vaga: lista com a companhia (ou "" se vazia) em cada amostra, já filtrada}.
    """
    tempos, passo = obs["tempos"], obs["passo"]
    n = len(tempos)
    janela = amostras(p["janela_mediana"], passo) | 1 if p["janela_mediana"] > 0 else 1
    k_c = amostras(p["confirmar_chegada"], passo)
    k_s = amostras(p["confirmar_saida"], passo)

    ocupacoes, estados = [], {}
    for v in obs["ids"]:
        vistos = obs["vistos"][v]
        base = preencher_encobertas(vistos)
        filtrado = histerese(mediana_movel([c != "" for c in base], janela), k_c, k_s)
        estado = [""] * n
        for valor, a0, b0 in sequencias(filtrado):
            if not valor:
                continue
            cortes = [a0] + trocas_de_companhia(vistos, a0, b0, k_c) + [b0]
            for a, b in zip(cortes[:-1], cortes[1:]):
                votos = Counter(c for c in vistos[a:b] if c and c != ENCOBERTA)
                companhia = votos.most_common(1)[0][0] if votos else "?"
                estado[a:b] = [companhia] * (b - a)
                ocupacoes.append({
                    "vaga": v, "companhia": companhia,
                    "chegada_s": tempos[a] if a > 0 else None,
                    "saida_s": tempos[b] if b < n else None,
                    "inicio_s": tempos[a], "fim_s": tempos[b - 1] + passo,
                    "votos": dict(votos),
                })
        estados[v] = estado
    ocupacoes.sort(key=lambda o: (o["inicio_s"], regioes.numero_vaga(o["vaga"])))
    return ocupacoes, estados


def lista_de_eventos(ocupacoes):
    """Ocupações -> eventos soltos {vaga, tipo ('chegada' ou 'saida'), t, companhia}."""
    eventos = []
    for o in ocupacoes:
        if o["chegada_s"] is not None:
            eventos.append({"vaga": o["vaga"], "tipo": "chegada", "t": o["chegada_s"], "companhia": o["companhia"]})
        if o["saida_s"] is not None:
            eventos.append({"vaga": o["vaga"], "tipo": "saida", "t": o["saida_s"], "companhia": o["companhia"]})
    return sorted(eventos, key=lambda e: e["t"])


# ============================================================
# GABARITO E AVALIAÇÃO
# ============================================================

def carregar_gabarito(nome_video):
    caminho = PASTA_ANOTACOES / f"ocupacao_{Path(nome_video).stem}.json"
    if not caminho.exists():
        return None
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    mudancas = {v: sorted((float(t), e) for t, e in lista) for v, lista in dados["mudancas"].items()}
    return {"inicio": float(dados["inicio_s"]), "fim": float(dados["max_visto"]),
            "mudancas": mudancas, "arquivo": caminho.name}


def estado_em(mudancas_vaga, t):
    estado = "?"
    for tm, e in mudancas_vaga:
        if tm <= t + 1e-6:
            estado = e
        else:
            break
    return estado


def eventos_do_gabarito(gab):
    """A primeira marcação de cada vaga é o estado inicial, não um evento."""
    eventos = []
    for v, lista in gab["mudancas"].items():
        anterior = None
        for t, e in lista:
            if anterior is not None and e != anterior:
                if anterior != "vazia":
                    eventos.append({"vaga": v, "tipo": "saida", "t": t, "companhia": anterior})
                if e != "vazia":
                    eventos.append({"vaga": v, "tipo": "chegada", "t": t, "companhia": e})
            anterior = e
    return sorted(eventos, key=lambda e: e["t"])


def ocupacoes_do_gabarito(gab):
    """Intervalos ocupados do gabarito, para a figura."""
    saida = []
    for v, lista in gab["mudancas"].items():
        for i, (t0, e) in enumerate(lista):
            t1 = lista[i + 1][0] if i + 1 < len(lista) else gab["fim"]
            if e != "vazia" and t1 > t0:
                saida.append({"vaga": v, "companhia": e, "inicio_s": t0, "fim_s": t1})
    return saida


def casar(previstos, gabarito, tolerancia=TOLERANCIA, vizinhas=False, por_companhia=False):
    """
    Casamento um a um entre eventos detectados e do gabarito: mesmo tipo, mesma
    vaga (ou vaga vizinha, se vizinhas=True) e diferença de tempo <= tolerância.
    Com por_companhia=True a vaga não importa, mas a companhia tem de ser a mesma:
    é o critério que interessa para contar chegadas e saídas por companhia.
    Pares mais próximos primeiro (vaga, depois tempo). Devolve lista de (i, j).
    """
    pares = []
    for i, a in enumerate(previstos):
        for j, b in enumerate(gabarito):
            if a["tipo"] != b["tipo"]:
                continue
            dt = abs(a["t"] - b["t"])
            if dt > tolerancia:
                continue
            if por_companhia:
                if a["companhia"] != b["companhia"]:
                    continue
                dv = 0
            else:
                dv = abs(regioes.numero_vaga(a["vaga"]) - regioes.numero_vaga(b["vaga"]))
                if dv > (1 if vizinhas else 0):
                    continue
            pares.append((dv, dt, i, j))
    usados_a, usados_b, casados = set(), set(), []
    for dv, dt, i, j in sorted(pares):
        if i not in usados_a and j not in usados_b:
            usados_a.add(i)
            usados_b.add(j)
            casados.append((i, j))
    return casados


def _prf(tp, n_prev, n_gab):
    prec = tp / n_prev if n_prev else 0.0
    rev = tp / n_gab if n_gab else 0.0
    f1 = 2 * prec * rev / (prec + rev) if prec + rev else 0.0
    return prec, rev, f1


def avaliar(obs, ocupacoes, estados, gab, tolerancia=TOLERANCIA, vagas=None):
    """Compara com o gabarito no trecho anotado. vagas: só essas (padrão: todas)."""
    vagas = list(obs["ids"]) if vagas is None else list(vagas)
    tempos = np.array(obs["tempos"])
    dentro = np.flatnonzero((tempos >= gab["inicio"] - 1e-6) & (tempos <= gab["fim"] + 1e-6))
    if len(dentro) == 0:
        raise SystemExit("As observações não cobrem o trecho anotado no gabarito.")
    ini, fim = float(tempos[dentro[0]]), float(tempos[dentro[-1]])

    # --- amostra a amostra ---
    c = Counter()
    for v in vagas:
        lista = gab["mudancas"].get(v, [])
        for i in dentro:
            g = estado_em(lista, tempos[i])
            if g == "?":
                continue
            ocupada = g != "vazia"
            visto, filtrado = obs["vistos"][v][i], estados[v][i]
            c["n"] += 1
            if visto != ENCOBERTA:
                c["n_bruto"] += 1
                c["bruto_ok"] += (visto != "") == ocupada
            c["filtrado_ok"] += (filtrado != "") == ocupada
            c["tp"] += ocupada and filtrado != ""
            c["fp"] += (not ocupada) and filtrado != ""
            c["fn"] += ocupada and filtrado == ""
            if ocupada and visto and visto != ENCOBERTA:
                c["cia_amostra_n"] += 1
                c["cia_amostra_ok"] += visto == g
            if ocupada and filtrado:
                c["cia_ocupacao_n"] += 1
                c["cia_ocupacao_ok"] += filtrado == g
    prec, rev, f1 = _prf(c["tp"], c["tp"] + c["fp"], c["tp"] + c["fn"])
    resultado = {
        "trecho": [ini, fim],
        "amostras": {
            "n": c["n"],
            "acuracia_bruta": c["bruto_ok"] / c["n_bruto"] if c["n_bruto"] else 0.0,
            "acuracia_filtrada": c["filtrado_ok"] / c["n"] if c["n"] else 0.0,
            "precisao": prec, "revocacao": rev, "f1": f1,
            "companhia_por_amostra": c["cia_amostra_ok"] / c["cia_amostra_n"] if c["cia_amostra_n"] else 0.0,
            "companhia_por_ocupacao": c["cia_ocupacao_ok"] / c["cia_ocupacao_n"] if c["cia_ocupacao_n"] else 0.0,
        },
    }

    # --- eventos ---
    margem = obs["passo"] / 2
    previstos = [e for e in lista_de_eventos(ocupacoes)
                 if ini - margem <= e["t"] <= fim + margem and e["vaga"] in vagas]
    gabarito = [e for e in eventos_do_gabarito(gab)
                if ini - margem <= e["t"] <= fim + margem and e["vaga"] in vagas]
    for tipo in ("chegada", "saida"):
        a = [e for e in previstos if e["tipo"] == tipo]
        b = [e for e in gabarito if e["tipo"] == tipo]
        mesma = casar(a, b, tolerancia)
        vizinha = casar(a, b, tolerancia, vizinhas=True)
        companhia = casar(a, b, tolerancia, por_companhia=True)
        dts = [a[i]["t"] - b[j]["t"] for i, j in mesma]
        cia = [a[i]["companhia"] == b[j]["companhia"] for i, j in mesma]
        resultado[tipo] = {
            "gabarito": len(b), "detectados": len(a), "certos": len(mesma),
            "precisao_revocacao_f1": _prf(len(mesma), len(a), len(b)),
            "certos_vaga_vizinha": len(vizinha),
            "precisao_revocacao_f1_vaga_vizinha": _prf(len(vizinha), len(a), len(b)),
            "certos_por_companhia": len(companhia),
            "precisao_revocacao_f1_por_companhia": _prf(len(companhia), len(a), len(b)),
            "erro_medio_s": float(np.mean(np.abs(dts))) if dts else None,
            "atraso_medio_s": float(np.mean(dts)) if dts else None,
            "companhia_certa": float(np.mean(cia)) if cia else None,
        }

    # --- contagem por companhia (o que o projeto quer responder) ---
    def por_cia(eventos, tipo):
        cont = Counter(e["companhia"] for e in eventos if e["tipo"] == tipo)
        return {k: cont.get(k, 0) for k in COMPANHIAS + (["?"] if cont.get("?") else [])}

    resultado["contagem"] = {tipo: {"gabarito": por_cia(gabarito, tipo), "detectado": por_cia(previstos, tipo)}
                             for tipo in ("chegada", "saida")}
    return resultado


def tabela_por_vaga(obs, ocupacoes, estados, gab):
    """Uma linha por vaga: acurácia amostra a amostra e eventos certos / gabarito / detectados."""
    linhas = {}
    for v in obs["ids"]:
        r = avaliar(obs, ocupacoes, estados, gab, vagas=[v])
        linhas[v] = {"acuracia": r["amostras"]["acuracia_filtrada"],
                     **{tipo: [r[tipo]["certos"], r[tipo]["gabarito"], r[tipo]["detectados"]]
                        for tipo in ("chegada", "saida")}}
    print("\n  Por vaga   acurácia   chegadas certas/gabarito/detectadas   saídas certas/gabarito/detectadas")
    for v, l in linhas.items():
        print(f"  {v:8s}   {l['acuracia']:7.3f}   {l['chegada'][0]:>14d} / {l['chegada'][1]} / {l['chegada'][2]}"
              f"   {l['saida'][0]:>22d} / {l['saida'][1]} / {l['saida'][2]}")
    return linhas


def mostrar_avaliacao(r, nome):
    a = r["amostras"]
    print(f"\nComparação com o gabarito ({nome}), trecho "
          f"{segundos_para_hms(r['trecho'][0])}-{segundos_para_hms(r['trecho'][1])} do vídeo")
    print(f"  Vaga ocupada ou vazia, amostra a amostra ({a['n']} vaga x amostra):")
    print(f"    acurácia sem filtro {a['acuracia_bruta']:.3f}   com filtro {a['acuracia_filtrada']:.3f}"
          f"   (precisão {a['precisao']:.3f}, revocação {a['revocacao']:.3f}, F1 {a['f1']:.3f})")
    print(f"    companhia certa: {a['companhia_por_amostra']:.1%} por amostra, "
          f"{a['companhia_por_ocupacao']:.1%} com o voto da ocupação")
    for tipo, titulo in (("chegada", "Chegadas"), ("saida", "Saídas")):
        e = r[tipo]
        p, rv, f = e["precisao_revocacao_f1"]
        pv, rvv, fv = e["precisao_revocacao_f1_vaga_vizinha"]
        extra = ""
        if e["erro_medio_s"] is not None:
            extra = (f", erro médio {e['erro_medio_s']:.0f} s (detecção {e['atraso_medio_s']:+.0f} s em média)"
                     + (f", companhia certa {e['companhia_certa']:.0%}" if e["companhia_certa"] is not None else ""))
        print(f"  {titulo}: gabarito {e['gabarito']}, detectadas {e['detectados']}, certas {e['certos']} "
              f"-> precisão {p:.2f}, revocação {rv:.2f}, F1 {f:.2f}{extra}")
        print(f"    aceitando a vaga vizinha: certas {e['certos_vaga_vizinha']} -> F1 {fv:.2f}")
        pc, rc, fc = e["precisao_revocacao_f1_por_companhia"]
        print(f"    só pela companhia, em qualquer vaga: certas {e['certos_por_companhia']} -> "
              f"precisão {pc:.2f}, revocação {rc:.2f}, F1 {fc:.2f}")
    print("  Chegadas por companhia (gabarito / detectado): " + ", ".join(
        f"{k.upper()} {r['contagem']['chegada']['gabarito'].get(k, 0)}/{r['contagem']['chegada']['detectado'].get(k, 0)}"
        for k in r["contagem"]["chegada"]["detectado"]))


def ajustar(obs, gab):
    """
    Busca em grade da janela da mediana e da histerese, pelo F1 médio de chegadas
    e saídas contra o gabarito. Muitas combinações empatam (o gabarito tem poucas
    dezenas de eventos), então só troca os parâmetros atuais se alguma combinação
    for estritamente melhor; entre as empatadas, fica a de filtros mais longos,
    que são mais robustos à noite (quando a detecção falha mais).
    """
    janelas = [0, 30, 50, 90]
    confirmacoes = [30, 60, 120, 180, 300, 600]
    base = carregar_parametros()
    atual = (base["janela_mediana"], base["confirmar_chegada"], base["confirmar_saida"])
    combinacoes = set(itertools.product(janelas, confirmacoes, confirmacoes)) | {atual}
    resultados = []
    for jm, cc, cs in combinacoes:
        p = {**base, "janela_mediana": jm, "confirmar_chegada": cc, "confirmar_saida": cs}
        ocup, est = extrair_eventos(obs, p)
        r = avaliar(obs, ocup, est, gab)
        f_c = r["chegada"]["precisao_revocacao_f1"][2]
        f_s = r["saida"]["precisao_revocacao_f1"][2]
        resultados.append(((f_c + f_s) / 2, jm + cc + cs, jm, cc, cs, f_c, f_s,
                           r["amostras"]["acuracia_filtrada"]))
    resultados.sort(reverse=True)
    print("\nMelhores combinações (F1 médio de chegadas e saídas; empates: filtros mais longos primeiro):")
    print("  mediana  chegada  saída    F1 cheg.  F1 saída  acurácia amostras")
    for f, _, jm, cc, cs, f_c, f_s, acc in resultados[:8]:
        marca = "  <- atual" if (jm, cc, cs) == atual else ""
        print(f"  {jm:5.0f} s  {cc:5.0f} s  {cs:5.0f} s   {f_c:7.3f}  {f_s:8.3f}  {acc:8.3f}{marca}")
    f_atual = next(r[0] for r in resultados if (r[2], r[3], r[4]) == atual)
    if f_atual >= resultados[0][0] - 1e-9:
        print(f"Os parâmetros atuais {atual} já estão entre os melhores; nada muda.")
        return base
    _, _, jm, cc, cs, _, _, _ = resultados[0]
    escolhidos = {"janela_mediana": float(jm), "confirmar_chegada": float(cc), "confirmar_saida": float(cs)}
    salvar_parametros(escolhidos)
    print(f"Salvo em {CAMINHO_PARAMETROS.relative_to(RAIZ)}: {escolhidos}")
    return {**base, **escolhidos}


# ============================================================
# OVERLAYS QUE APARECEM E SOMEM, EM OBSERVAÇÕES JÁ SALVAS
# ============================================================

def marcar_encobertas(video, inicio=None, fim=None, progresso=True):
    """
    Passa pelas amostras já observadas (só lendo os quadros, sem detectar de novo)
    e marca como "encoberta" a vaga escondida por um overlay naquela amostra.
    Serve para observações feitas antes de vagas/overlays.py existir.
    """
    obs = carregar_observacoes(Path(video).name)
    leitor = LeitorVideo(video)
    dx, dy = obs["deslocamento"][:2]
    cfg_video = regioes.deslocar_configuracao(regioes.carregar(), dx, dy)
    verificador = overlays.Verificador(cfg_video, (leitor.altura, leitor.largura, 3))
    if not verificador.overlays:
        leitor.fechar()
        raise SystemExit(f"Nenhum overlay em {overlays.CAMINHO.relative_to(RAIZ)}.")
    a = -1 if inicio is None else inicio
    b = 10 ** 9 if fim is None else fim
    indices = [i for i, t in enumerate(obs["tempos"]) if a - 1e-6 <= t <= b + 1e-6]
    marcadas = Counter()
    t0 = time.perf_counter()
    try:
        for n, i in enumerate(indices, 1):
            quadro = leitor.quadro_em(obs["tempos"][i])
            if quadro is None:
                break
            for v in verificador.encobertas(quadro):
                obs["vistos"][v][i] = ENCOBERTA
                marcadas[v] += 1
            if progresso and n % 300 == 0:
                print(f"  {segundos_para_hms(obs['tempos'][i])}  {n}/{len(indices)} amostras "
                      f"({(time.perf_counter() - t0) / n:.2f} s cada)", flush=True)
    finally:
        leitor.fechar()
    caminho_observacoes(obs["video"]).write_text(json.dumps(obs, ensure_ascii=False), encoding="utf-8")
    return marcadas, len(indices)


# ============================================================
# MARGEM DO RECORTE PARA A COMPANHIA
# ============================================================

def caudas_detectadas_anotadas(split, cfg, quadro_ref):
    """
    Roda o detector nos quadros anotados de um split e devolve, para cada cauda
    detectada cujo centro cai numa caixa anotada: (imagem, cauda detectada,
    companhia real, caixa anotada em coordenadas da imagem).
    """
    from vagas.dados_anotados import PASTA_IMAGENS, caudas_alinhadas, deslocamentos_por_video

    modelo, p_oc = ocupacao.carregar_modelo(), ocupacao.carregar_parametros()
    ancoras = anc.carregar_ancoras()
    desloc = deslocamentos_por_video(cfg, quadro_ref)
    por_imagem = {}
    for c in caudas_alinhadas(cfg, quadro_ref, splits=(split,)):
        por_imagem.setdefault(c["filename"], []).append(c)
    detectores = {}
    for nome, lista in sorted(por_imagem.items()):
        video = lista[0]["video"]
        dx, dy, _ = desloc[video]
        img = ler_imagem(PASTA_IMAGENS / nome)
        if video not in detectores:
            detectores[video] = ocupacao.Detector(regioes.deslocar_configuracao(cfg, dx, dy),
                                                  anc.deslocar_ancoras(ancoras, dx, dy),
                                                  modelo, p_oc, img.shape)
        for cd in detectores[video].detectar(img):
            x, y = cd["centro"]
            alvo = next((c for c in lista
                         if c["caixa"][0] + dx - 4 <= x <= c["caixa"][2] + dx + 4
                         and c["caixa"][1] + dy - 4 <= y <= c["caixa"][3] + dy + 4), None)
            if alvo is not None:
                bx0, by0, bx1, by1 = alvo["caixa"]
                yield (img, cd, hsv_knn.NOMES.get(alvo["classe"], alvo["classe"]),
                       (bx0 + dx, by0 + dy, bx1 + dx - 1, by1 + dy - 1))


def carregar_classificador(p=None):
    """k-NN de companhia escolhido pelo --ajustar-recorte (padrão: o treinado nos recortes anotados)."""
    p = p or carregar_parametros()
    if p.get("modelo_cia", "recortes") != "recortes" and CAMINHO_KNN_DETECCOES.exists():
        dados = np.load(CAMINHO_KNN_DETECCOES)
        return dados["x"], dados["y"], int(dados["k"])
    return hsv_knn.carregar_modelo()


def ajustar_recorte(margens=(0.0, 0.1, 0.2)):
    """
    O classificador de companhia foi treinado com recortes das caixas anotadas,
    mas no vídeo só temos a mancha de cor detectada, que costuma ser menor que a
    cauda (e às vezes pega um pedaço da vizinha). Aqui comparamos, nas caudas
    DETECTADAS dos quadros anotados:
      - a margem em volta da mancha (0, 10%, 20% do tamanho);
      - o conjunto de treino do k-NN: os recortes anotados (como antes), as
        próprias manchas detectadas nos quadros de treino, ou os dois juntos.
    A escolha é pela acurácia na validação (14/08); o teste (video1BQ) só é relatado.
    """
    cfg = regioes.carregar()
    quadro_ref = ler_imagem(RAIZ / cfg["referencia"]["imagem"])
    knn_x, knn_y, knn_k = hsv_knn.carregar_modelo()
    indice = {hsv_knn.NOMES[c]: i for i, c in enumerate(hsv_knn.CLASSES)}

    dados = {}
    for split in ("train", "val", "test"):
        d = {"y": [], "caixa": [], **{m: [] for m in margens}}
        for img, cd, real, caixa_img in caudas_detectadas_anotadas(split, cfg, quadro_ref):
            d["y"].append(indice[real])
            d["caixa"].append(hsv_knn.caracteristica(recorte_da_cauda(img, caixa_img, -0.05)))
            for m in margens:
                d[m].append(hsv_knn.caracteristica(recorte_da_cauda(img, cd["caixa"], m)))
        dados[split] = {k: np.array(v) for k, v in d.items()}
        print(f"{split}: {len(d['y'])} caudas detectadas e casadas com uma caixa anotada")

    def acuracia(x, y, split, chave):
        prev = hsv_knn.classificar(x, y, dados[split][chave], knn_k)
        return float((prev == dados[split]["y"]).mean())

    tr = dados["train"]
    treinos = {
        "recortes": lambda m: (knn_x, knn_y),
        "deteccoes": lambda m: (tr[m], tr["y"]),
        "ambos": lambda m: (np.vstack([knn_x, tr[m]]), np.concatenate([knn_y, tr["y"]])),
    }
    print(f"\nReferência (caixa anotada, k-NN dos recortes): validação "
          f"{acuracia(knn_x, knn_y, 'val', 'caixa'):.1%}, teste {acuracia(knn_x, knn_y, 'test', 'caixa'):.1%}")
    print("\nNa mancha detectada:   margem   validação   teste")
    resultados = {}
    for ordem, (nome, treino) in enumerate(treinos.items()):
        for m in margens:
            x, y = treino(m)
            resultados[(nome, m)] = (acuracia(x, y, "val", m), acuracia(x, y, "test", m), ordem)
            r = resultados[(nome, m)]
            print(f"  k-NN com {nome:9s}      {m:4.0%}     {r[0]:6.1%}    {r[1]:6.1%}")

    # Regra de um erro-padrão: entre as opções a até 1 erro-padrão da melhor na
    # validação (diferenças menores que isso são ruído com ~150 caudas), fica a
    # mais simples (treino com os recortes, depois margem menor).
    n_val = len(dados["val"]["y"])
    melhor_val = max(r[0] for r in resultados.values())
    erro_padrao = (melhor_val * (1 - melhor_val) / n_val) ** 0.5
    candidatas = [c for c, r in resultados.items() if r[0] >= melhor_val - erro_padrao]
    nome, m = min(candidatas, key=lambda c: (resultados[c][2], c[1]))
    print(f"\nMelhor na validação: {melhor_val:.1%} (erro-padrão {erro_padrao:.1%} com {n_val} caudas)")
    if nome != "recortes":
        x, y = treinos[nome](m)
        np.savez(CAMINHO_KNN_DETECCOES, x=x, y=y, k=knn_k)
    salvar_parametros({"expansao": float(m), "modelo_cia": nome})
    print(f"Escolhido (a mais simples dentro de 1 erro-padrão): k-NN com {nome}, margem {m:.0%} "
          f"(validação {resultados[(nome, m)][0]:.1%}, teste {resultados[(nome, m)][1]:.1%}). "
          f"Salvo em {CAMINHO_PARAMETROS.relative_to(RAIZ)}")
    x, y = treinos[nome](m)
    for split, titulo in (("val", "Validação (14/08)"), ("test", "Teste (video1BQ)")):
        hsv_knn.relatorio(titulo + ", mancha detectada", dados[split]["y"],
                          hsv_knn.classificar(x, y, dados[split][m], knn_k))
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    (PASTA_SAIDA / "ajuste_recorte.json").write_text(json.dumps(
        {f"{n}_margem{mm}": {"validacao": r[0], "teste": r[1]} for (n, mm), r in resultados.items()},
        indent=1), encoding="utf-8")


# ============================================================
# SAÍDAS
# ============================================================

def salvar_tabelas(obs, ocupacoes, estados):
    curto = nome_curto(obs["video"])
    hora0 = obs.get("hora0")
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    with open(PASTA_SAIDA / f"eventos_{curto}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vaga", "companhia", "chegada_relogio", "saida_relogio",
                    "chegada_video", "saida_video", "chegada_s", "saida_s", "votos"])
        for o in ocupacoes:
            w.writerow([o["vaga"], o["companhia"],
                        relogio(o["chegada_s"], hora0) if o["chegada_s"] is not None else "antes do início",
                        relogio(o["saida_s"], hora0) if o["saida_s"] is not None else "depois do fim",
                        segundos_para_hms(o["chegada_s"]) if o["chegada_s"] is not None else "",
                        segundos_para_hms(o["saida_s"]) if o["saida_s"] is not None else "",
                        o["chegada_s"] if o["chegada_s"] is not None else "",
                        o["saida_s"] if o["saida_s"] is not None else "",
                        " ".join(f"{k}:{v}" for k, v in sorted(o["votos"].items()))])
    with open(PASTA_SAIDA / f"ocupacao_{curto}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_video", "relogio"] + [c for v in obs["ids"] for c in (f"{v}_visto", f"{v}_filtrado")])
        for i, t in enumerate(obs["tempos"]):
            w.writerow([segundos_para_hms(t), relogio(t, hora0)]
                       + [c for v in obs["ids"] for c in (obs["vistos"][v][i], estados[v][i])])
    return PASTA_SAIDA / f"eventos_{curto}.csv"


def figura(obs, ocupacoes, caminho, gab=None, titulo=None):
    """
    Linha do tempo: uma faixa por vaga com as ocupações detectadas e, embaixo de
    cada uma, as amostras em que a cauda foi vista. Com o gabarito, mostra só o
    trecho anotado e uma faixa a mais por vaga com a ocupação anotada.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    ids = obs["ids"]
    hora0 = obs.get("hora0") or 0.0
    passo = obs["passo"]
    por_linha = 2 if gab else 1
    t_ini, t_fim = obs["tempos"][0], obs["tempos"][-1] + passo
    if gab:
        t_ini, t_fim = max(t_ini, gab["inicio"]), min(t_fim, gab["fim"])
    horas = lambda t: (t + hora0) / 3600.0  # noqa: E731

    fig, ax = plt.subplots(figsize=(13, 1.3 + 0.42 * len(ids) * por_linha))
    largura_total = horas(t_fim) - horas(t_ini)
    texto_sec = "#666666"

    def barras(lista, y, altura):
        for o in lista:
            a, b = max(o["inicio_s"], t_ini), min(o["fim_s"], t_fim)
            if b <= a:
                continue
            cia = o["companhia"]
            ax.broken_barh([(horas(a), horas(b) - horas(a))], (y - altura / 2, altura),
                           facecolors=CORES.get(cia, CORES["?"]), edgecolor="white", linewidth=1.5)
            if (horas(b) - horas(a)) > 0.045 * largura_total:
                ax.text((horas(a) + horas(b)) / 2, y, cia.upper(), ha="center", va="center",
                        fontsize=7.5, color=COR_TEXTO.get(cia, "#191919"))

    rotulos, posicoes = [], []
    gab_ocup = ocupacoes_do_gabarito(gab) if gab else []
    for k, v in enumerate(ids):
        y = k * por_linha
        barras([o for o in ocupacoes if o["vaga"] == v], y, 0.62)
        vistos = obs["vistos"][v]
        vistas = [(t, c) for t, c in zip(obs["tempos"], vistos) if c and c != ENCOBERTA and t_ini <= t <= t_fim]
        xs = [horas(t) for t, c in vistas]
        cs = [CORES.get(c, CORES["?"]) for t, c in vistas]
        if xs:
            ax.scatter(xs, [y - 0.42] * len(xs), s=6, c=cs, marker="|", linewidths=0.8)
        rotulos.append(f"{v}  detectado" if gab else v)
        posicoes.append(y)
        if gab:
            barras([o for o in gab_ocup if o["vaga"] == v], y + 1, 0.5)
            rotulos.append("gabarito")
            posicoes.append(y + 1)
        if k:
            ax.axhline(y - 0.5, color="#e3e3e3", linewidth=0.8, zorder=0)

    ax.set_yticks(posicoes)
    ax.set_yticklabels(rotulos, fontsize=8.5)
    for rotulo in ax.get_yticklabels():
        if rotulo.get_text() == "gabarito":
            rotulo.set_color(texto_sec)
    ax.set_ylim(len(ids) * por_linha - 0.5, -0.6)
    ax.set_xlim(horas(t_ini), horas(t_fim))
    passo_eixo = 0.25 if largura_total <= 3 else 0.5 if largura_total <= 6 else 1.0
    ax.xaxis.set_major_locator(MultipleLocator(passo_eixo))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: f"{int(x) % 24:02d}:{int(round((x % 1) * 60)) % 60:02d}"))
    ax.tick_params(axis="x", labelsize=8.5, colors=texto_sec)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.set_xlabel("hora do relógio da live" if obs.get("hora0") is not None else "tempo do vídeo",
                  fontsize=8.5, color=texto_sec)

    presentes = [c for c in COMPANHIAS if any(o["companhia"] == c for o in ocupacoes + gab_ocup)]
    legenda = [Patch(facecolor=CORES[c], label=c.upper()) for c in presentes]
    legenda.append(Line2D([], [], marker="|", linestyle="none", color="#888888", markersize=7,
                          label="amostra em que a cauda foi vista"))
    ax.legend(handles=legenda, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(legenda),
              frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.4)
    titulo = titulo or ("Detecção x gabarito" if gab else "Ocupação das vagas")
    ax.set_title(f"{titulo}, {nome_curto(obs['video'])} "
                 f"({relogio(t_ini, hora0)[:5]} a {relogio(t_fim, hora0)[:5]})",
                 loc="left", fontsize=11, pad=26, color="#191919")
    fig.tight_layout()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return caminho


def resumo(obs, ocupacoes):
    hora0 = obs.get("hora0")
    eventos = lista_de_eventos(ocupacoes)
    for tipo, titulo in (("chegada", "Chegadas"), ("saida", "Saídas")):
        cont = Counter(e["companhia"] for e in eventos if e["tipo"] == tipo)
        print(f"{titulo}: {sum(cont.values())}  ("
              + ", ".join(f"{k.upper()} {cont[k]}" for k in COMPANHIAS + ["?"] if cont.get(k)) + ")")
    print("\nOcupações (hora do relógio):")
    for o in ocupacoes:
        cheg = relogio(o["chegada_s"], hora0) if o["chegada_s"] is not None else "  (antes)"
        said = relogio(o["saida_s"], hora0) if o["saida_s"] is not None else "(depois)"
        print(f"  {o['vaga']:3s} {o['companhia'].upper():6s} {cheg:>9s} -> {said:>9s}")


# ============================================================
# RESUMO DE TODOS OS VÍDEOS PROCESSADOS
# ============================================================

def resumo_dos_videos(vagas_confiaveis=None):
    """
    Chegadas e saídas por companhia em cada vídeo já processado (observacoes_*.json),
    com os parâmetros atuais. vagas_confiaveis: conta também só essas vagas.
    Salva experiments/eventos/resumo_por_video.csv e resumo_por_video.png.
    """
    p = carregar_parametros()
    linhas = []

    def ordem(caminho):  # por data (dd-mm-aa no nome); os sem data no fim
        partes = caminho.stem.replace("observacoes_", "").split("-")
        if len(partes) == 3 and all(x.isdigit() for x in partes):
            return (0, partes[2], partes[1], partes[0])
        return (1, caminho.stem, "", "")

    for caminho in sorted(PASTA_SAIDA.glob("observacoes_*.json"), key=ordem):
        obs = json.loads(caminho.read_text(encoding="utf-8"))
        ocupacoes, _ = extrair_eventos(obs, p)
        eventos = lista_de_eventos(ocupacoes)
        hora0 = obs.get("hora0")
        base = {"video": nome_curto(obs["video"]),
                "de": relogio(obs["tempos"][0], hora0)[:5], "ate": relogio(obs["tempos"][-1], hora0)[:5],
                "horas": round((obs["tempos"][-1] - obs["tempos"][0]) / 3600, 1)}
        grupos = [("todas", obs["ids"])]
        if vagas_confiaveis:
            grupos.append(("-".join([vagas_confiaveis[0], vagas_confiaveis[-1]]), vagas_confiaveis))
        for nome_grupo, vagas in grupos:
            for tipo in ("chegada", "saida"):
                cont = Counter(e["companhia"] for e in eventos if e["tipo"] == tipo and e["vaga"] in vagas)
                linhas.append({**base, "vagas": nome_grupo, "tipo": tipo,
                               **{c: cont.get(c, 0) for c in COMPANHIAS}, "total": sum(cont.values())})
    if not linhas:
        raise SystemExit("Nenhuma observação salva em experiments/eventos/.")
    with open(PASTA_SAIDA / "resumo_por_video.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)

    print("Chegadas por companhia em cada vídeo (todas as vagas):")
    print("  vídeo        horário          GOL  LATAM  AZUL  OUTRA  total")
    for l in linhas:
        if l["tipo"] == "chegada" and l["vagas"] == "todas":
            print(f"  {l['video']:11s}  {l['de']} a {l['ate']}   {l['gol']:4d} {l['latam']:6d} {l['azul']:5d} "
                  f"{l['outra']:6d} {l['total']:6d}")
    figura_resumo([l for l in linhas if l["tipo"] == "chegada" and l["vagas"] == "todas"],
                  PASTA_SAIDA / "resumo_por_video.png")
    print(f"Salvo em {PASTA_SAIDA.relative_to(RAIZ)}: resumo_por_video.csv e resumo_por_video.png")
    return linhas


def figura_resumo(linhas, caminho):
    """Barras empilhadas: chegadas por companhia em cada vídeo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(10, 0.75 * len(linhas) + 1.6))
    rotulos = []
    for k, l in enumerate(linhas):
        x = 0
        for cia in COMPANHIAS:
            n = l[cia]
            if n:
                ax.barh(k, n, left=x, height=0.6, color=CORES[cia], edgecolor="white", linewidth=2)
                if n >= 3:
                    ax.text(x + n / 2, k, str(n), ha="center", va="center", fontsize=9, color=COR_TEXTO[cia])
                x += n
        ax.text(x + 0.6, k, f"{l['total']} chegadas", va="center", fontsize=9, color="#191919")
        rotulos.append(f"{l['video']}\n{l['de']}-{l['ate']}")
    ax.set_yticks(range(len(linhas)))
    ax.set_yticklabels(rotulos, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(l["total"] for l in linhas) * 1.18)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="x", colors="#666666", labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("chegadas detectadas no trecho gravado", fontsize=8.5, color="#666666")
    ax.legend(handles=[Patch(facecolor=CORES[c], label=c.upper()) for c in COMPANHIAS],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=8.5)
    ax.set_title("Chegadas por companhia em cada vídeo", loc="left", fontsize=11, pad=24, color="#191919")
    fig.tight_layout()
    fig.savefig(caminho, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# LINHA DE COMANDO
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Ocupação das vagas e eventos de chegada e saída.")
    parser.add_argument("--video", help="caminho ou parte do nome (ex.: 30-07, video1BQ)")
    parser.add_argument("--inicio", default=None, help="tempo inicial no vídeo (hh:mm:ss); padrão: início")
    parser.add_argument("--fim", default=None, help="tempo final no vídeo (hh:mm:ss); padrão: fim do vídeo")
    parser.add_argument("--passo", type=float, default=None, help="segundos entre amostras (padrão 10)")
    parser.add_argument("--reusar", action="store_true", help="usa as observações salvas (não lê o vídeo)")
    parser.add_argument("--juntar", action="store_true",
                        help="junta com as observações já salvas (para processar o vídeo em pedaços)")
    parser.add_argument("--ajustar", action="store_true",
                        help="escolhe mediana e histerese pelo gabarito deste vídeo")
    parser.add_argument("--ajustar-recorte", action="store_true",
                        help="escolhe a margem do recorte da companhia nos quadros anotados")
    parser.add_argument("--resumo", action="store_true",
                        help="chegadas e saídas por companhia em todos os vídeos já processados")
    parser.add_argument("--marcar-overlays", action="store_true",
                        help="marca nas observações salvas as amostras em que um overlay escondia a vaga")
    args = parser.parse_args()

    if args.ajustar_recorte:
        ajustar_recorte()
        return
    if args.resumo:
        resumo_dos_videos(vagas_confiaveis=["V1", "V2", "V3", "V4", "V5"])
        return
    if not args.video:
        parser.error("informe --video (ou use --ajustar-recorte ou --resumo)")

    video = encontrar_video(args.video)
    p = carregar_parametros()
    inicio = hms_para_segundos(args.inicio) if args.inicio else None
    fim = hms_para_segundos(args.fim) if args.fim else None

    if args.marcar_overlays:
        marcadas, n = marcar_encobertas(video, inicio, fim)
        print(f"{n} amostras verificadas; encobertas por overlay: "
              + (", ".join(f"{v} {k}" for v, k in sorted(marcadas.items())) or "nenhuma"))
        print("Rode de novo com --reusar para refazer eventos, figuras e comparação.")
        return

    if args.reusar:
        obs = carregar_observacoes(video.name)
        print(f"Observações de {video.name}: {len(obs['tempos'])} amostras "
              f"({segundos_para_hms(obs['tempos'][0])} a {segundos_para_hms(obs['tempos'][-1])})")
    else:
        passo = args.passo or p["passo"]
        a, b = inicio or 0.0, fim if fim is not None else 10 ** 9
        print(f"Processando {video.name} de {segundos_para_hms(a)} até "
              f"{args.fim or 'o fim'}, um quadro a cada {passo:.0f} s")
        obs = observar_video(video, a, b, passo)
        print(f"{len(obs['tempos'])} amostras, {obs['segundos_por_amostra']:.2f} s por amostra.")
        caminho, obs = salvar_observacoes(obs, juntar=args.juntar)
        print(f"Observações em {caminho.relative_to(RAIZ)} "
              f"({segundos_para_hms(obs['inicio'])} a {segundos_para_hms(obs['fim'])}, {len(obs['tempos'])} amostras)")

    gab = carregar_gabarito(video.name)
    if args.ajustar:
        if gab is None:
            raise SystemExit(f"Não há gabarito em {PASTA_ANOTACOES.name}/ para este vídeo.")
        p = ajustar(obs, gab)

    # filtra tudo o que foi observado e só depois recorta o trecho pedido (com --reusar)
    todas, estados_todos = extrair_eventos(obs, p)
    print(f"\nFiltros: mediana {p['janela_mediana']:.0f} s, confirma chegada em "
          f"{p['confirmar_chegada']:.0f} s e saída em {p['confirmar_saida']:.0f} s")
    trecho, ocupacoes, estados = recortar_trecho(obs, todas, estados_todos,
                                                 inicio if args.reusar else None,
                                                 fim if args.reusar else None)
    resumo(trecho, ocupacoes)
    tabela = salvar_tabelas(trecho, ocupacoes, estados)
    curto = nome_curto(video.name)
    figuras = [figura(trecho, ocupacoes, PASTA_SAIDA / f"linha_do_tempo_{curto}.png")]
    if gab:
        figuras.append(figura(obs, todas, PASTA_SAIDA / f"comparacao_{curto}.png", gab,
                              titulo="Clássico x gabarito"))
    print(f"\nSalvo em {PASTA_SAIDA.relative_to(RAIZ)}: {tabela.name}, ocupacao_{curto}.csv, "
          + ", ".join(f.name for f in figuras))

    if gab:
        r = avaliar(obs, todas, estados_todos, gab)
        mostrar_avaliacao(r, gab["arquivo"])
        r["por_vaga"] = tabela_por_vaga(obs, todas, estados_todos, gab)
        r["parametros"] = {k: p[k] for k in ("janela_mediana", "confirmar_chegada", "confirmar_saida")}
        r["passo"], r["expansao"] = obs["passo"], obs["expansao"]
        (PASTA_SAIDA / f"avaliacao_{curto}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        print(f"(Sem gabarito em {PASTA_ANOTACOES.name}/ para este vídeo; nada a comparar.)")


if __name__ == "__main__":
    main()
