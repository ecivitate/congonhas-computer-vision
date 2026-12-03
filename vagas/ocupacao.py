"""
Detecção das caudas e da ocupação das vagas em um quadro.

1. Modelo de cor da cauda por retroprojeção de histograma (Swain e Ballard, 1991).
   Nos quadros de treino, junta-se o histograma 2D de matiz x saturação dos
   pixels de cauda (dentro das caixas anotadas) e o do fundo das vagas
   (asfalto, fuselagens, pontes de embarque, veículos: fora das caixas).
       P(cauda | h, s) = Hc(h, s) / (Hc(h, s) + Hf(h, s))
   com os dois histogramas normalizados. É uma tabela 30 x 32.
       python -m vagas.ocupacao treinar

2. Em um quadro: HSV -> P(cauda) em cada pixel (consulta na tabela) ->
   limiar -> abertura e fechamento -> componentes conexos -> manchas com
   área mínima. Cada mancha é uma cauda.

3. A base de cada cauda (centro x, linha de baixo) vai para a vaga pela
   âncora mais próxima (vagas/ancoras.py), no máximo uma cauda por vaga.

Avaliação nos quadros anotados (o gabarito são as caixas do Eduardo):
       python -m vagas.ocupacao ajustar     (escolhe limiar e área na validação)
       python -m vagas.ocupacao avaliar     (resultado final no teste)
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv import filtros
from cv.componentes import rotular, estatisticas
from cv.video import ler_imagem, salvar_imagem
from vagas import regioes, ancoras as anc
from vagas.dados_anotados import (caudas_alinhadas, deslocamentos_por_video,
                                  carregar_imagens, PASTA_IMAGENS)

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_MODELO = RAIZ / "config" / "modelo_cor.npz"
CAMINHO_PARAMETROS = RAIZ / "config" / "parametros_ocupacao.json"
PASTA_RESULTADOS = RAIZ / "experiments" / "ocupacao"

PARAMETROS_PADRAO = {
    "bins_h": 30,          # matiz 0-180 em 30 faixas
    "bins_s": 32,          # saturação 0-256 em 32 faixas
    "v_min": 30,           # pixels mais escuros que isso não têm cor confiável
    "limiar": 0.6,         # P(cauda) mínima
    "abrir": 3,            # abertura: tira pontinhos
    "fechar": 7,           # fechamento: junta as partes de uma mesma cauda
    "area_min": 40,        # área mínima da mancha, em pixels
    "frac_altura": 0.45,   # a mancha precisa ter pelo menos esta fração da altura
                           # esperada de uma cauda naquela profundidade da imagem
    "margem_regiao": 15,   # quanto a região das vagas é ampliada em volta dos polígonos
}


def carregar_parametros():
    p = dict(PARAMETROS_PADRAO)
    if CAMINHO_PARAMETROS.exists():
        p.update(json.loads(CAMINHO_PARAMETROS.read_text(encoding="utf-8")))
    return p


# ============================================================
# REGIÃO DE BUSCA
# ============================================================

def regiao_das_vagas(cfg_video, forma, margem):
    """Polígonos das vagas ampliados, sem os overlays. Devolve máscara e caixa (x0, y0, x1, y1)."""
    mascara = regioes.mascara_poligonos(forma, regioes.poligonos(cfg_video, "vagas"))
    mascara = filtros.dilatar(mascara, 2 * margem + 1)
    mascara &= regioes.mascara_valida(cfg_video, forma)
    ys, xs = np.nonzero(mascara)
    return mascara, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _indices_hs(hsv, p):
    ih = np.clip((hsv[..., 0] / 180.0 * p["bins_h"]).astype(np.int32), 0, p["bins_h"] - 1)
    is_ = np.clip((hsv[..., 1] / 256.0 * p["bins_s"]).astype(np.int32), 0, p["bins_s"] - 1)
    return ih, is_


# ============================================================
# 1. MODELO DE COR
# ============================================================

def treinar_modelo(cfg, quadro_ref, p):
    caudas = caudas_alinhadas(cfg, quadro_ref, splits=("train",))
    deslocamentos = deslocamentos_por_video(cfg, quadro_ref)
    por_imagem = {}
    for c in caudas:
        por_imagem.setdefault(c["filename"], []).append(c)

    n_bins = p["bins_h"] * p["bins_s"]
    hist_cauda = np.zeros(n_bins)
    hist_fundo = np.zeros(n_bins)

    for nome, lista in por_imagem.items():
        img = ler_imagem(PASTA_IMAGENS / nome)
        dx, dy, _ = deslocamentos[lista[0]["video"]]
        cfg_v = regioes.deslocar_configuracao(cfg, dx, dy)
        regiao, (x0, y0, x1, y1) = regiao_das_vagas(cfg_v, img.shape, p["margem_regiao"])

        recorte = img[y0:y1, x0:x1]
        regiao = regiao[y0:y1, x0:x1]
        hsv = filtros.bgr_para_hsv(recorte)
        valido = regiao & (hsv[..., 2] >= p["v_min"])

        em_cauda = np.zeros(regiao.shape, dtype=bool)
        perto_de_cauda = np.zeros(regiao.shape, dtype=bool)
        for c in lista:
            bx0, by0, bx1, by1 = c["caixa"]
            bx0, bx1 = bx0 + dx - x0, bx1 + dx - x0
            by0, by1 = by0 + dy - y0, by1 + dy - y0
            w, h = bx1 - bx0, by1 - by0
            # cauda: a caixa encolhida 10% (as bordas da caixa têm céu e asfalto)
            em_cauda[max(int(by0 + 0.1 * h), 0):max(int(by1 - 0.1 * h), 0),
                     max(int(bx0 + 0.1 * w), 0):max(int(bx1 - 0.1 * w), 0)] = True
            perto_de_cauda[max(int(by0) - 4, 0):max(int(by1) + 4, 0),
                           max(int(bx0) - 4, 0):max(int(bx1) + 4, 0)] = True

        ih, is_ = _indices_hs(hsv, p)
        indice = ih * p["bins_s"] + is_
        hist_cauda += np.bincount(indice[valido & em_cauda], minlength=n_bins)
        hist_fundo += np.bincount(indice[valido & ~perto_de_cauda], minlength=n_bins)

    # suaviza um pouco (generaliza para cores vizinhas) e normaliza
    hc = filtros.suavizar_gaussiano(hist_cauda.reshape(p["bins_h"], p["bins_s"]), sigma=0.8, tamanho=3)
    hf = filtros.suavizar_gaussiano(hist_fundo.reshape(p["bins_h"], p["bins_s"]), sigma=0.8, tamanho=3)
    hc /= max(hc.sum(), 1e-9)
    hf /= max(hf.sum(), 1e-9)
    prob = hc / np.maximum(hc + hf, 1e-12)
    prob[(hc + hf) < 1e-7] = 0.0           # cor nunca vista: não é cauda
    # altura esperada de uma cauda em função da linha da base (perspectiva:
    # quanto mais alto na imagem, mais longe e menor): reta por mínimos quadrados
    ys = np.array([c["base"][1] for c in caudas])
    alturas = np.array([c["caixa"][3] - c["caixa"][1] for c in caudas])
    altura = np.polyfit(ys, alturas, 1)
    return (prob.astype(np.float32), altura, int(hist_cauda.sum()), int(hist_fundo.sum()),
            len(por_imagem))


def carregar_modelo():
    dados = np.load(CAMINHO_MODELO)
    return {"prob": dados["prob"], "altura": dados["altura"]}


def altura_esperada(modelo, y):
    a, b = modelo["altura"]
    return a * y + b


# ============================================================
# 2 e 3. DETECÇÃO EM UM QUADRO
# ============================================================

class Detector:
    """Guarda o que não muda entre quadros de um mesmo vídeo (região, âncoras)."""

    def __init__(self, cfg_video, ancoras_video, modelo, p, forma):
        self.cfg = cfg_video
        self.ids = [v["id"] for v in cfg_video["vagas"]]
        self.ancoras = ancoras_video
        self.modelo = modelo
        self.p = p
        self.regiao, self.caixa = regiao_das_vagas(cfg_video, forma, p["margem_regiao"])
        # o modelo de altura foi ajustado em coordenadas da referência
        self.dy = float(cfg_video.get("deslocamento_aplicado", [0.0, 0.0])[1])

    def detectar(self, quadro, devolver_mascara=False):
        p = self.p
        x0, y0, x1, y1 = self.caixa
        recorte = quadro[y0:y1, x0:x1]
        regiao = self.regiao[y0:y1, x0:x1]

        hsv = filtros.bgr_para_hsv(recorte)
        ih, is_ = _indices_hs(hsv, p)
        prob = self.modelo["prob"][ih, is_]
        mascara = (prob >= p["limiar"]) & (hsv[..., 2] >= p["v_min"]) & regiao
        if p["abrir"] > 1:
            mascara = filtros.abrir(mascara, p["abrir"])
        if p["fechar"] > 1:
            mascara = filtros.fechar(mascara, p["fechar"])

        rot, n = rotular(mascara)
        manchas = []
        for e in estatisticas(rot, n):
            altura = e["caixa"][3] - e["caixa"][1] + 1
            esperada = altura_esperada(self.modelo, e["base"][1] + y0 - self.dy)
            if e["area"] >= p["area_min"] and altura >= p["frac_altura"] * esperada:
                manchas.append(e)

        caudas = []
        for e in manchas:
            cx0, cy0, cx1, cy1 = e["caixa"]
            caudas.append({
                "caixa": (cx0 + x0, cy0 + y0, cx1 + x0, cy1 + y0),
                "base": (e["base"][0] + x0, e["base"][1] + y0),
                "centro": ((cx0 + cx1) / 2 + x0, (cy0 + cy1) / 2 + y0),
                "area": e["area"],
                "prob_media": float(prob[rot == e["rotulo"]].mean()),
                "rotulo": e["rotulo"],
                "vaga": None,
            })

        if caudas:
            cand = anc.candidatos(self.cfg, [c["centro"] for c in caudas])
            vagas = anc.atribuir(self.ancoras, self.ids, cand, [c["base"] for c in caudas])
            for c, v in zip(caudas, vagas):
                c["vaga"] = v

        if devolver_mascara:
            return caudas, (mascara, rot, (x0, y0))
        return caudas


def desenhar_deteccoes(quadro, cfg_video, caudas, mascara_info=None):
    img = regioes.desenhar(quadro, cfg_video, alpha=0.0)
    if mascara_info is not None:
        mascara, _, (x0, y0) = mascara_info
        camada = img[y0:y0 + mascara.shape[0], x0:x0 + mascara.shape[1]]
        camada[mascara] = (0.5 * camada[mascara] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
    for c in caudas:
        x0, y0, x1, y1 = c["caixa"]
        cor = (0, 255, 0) if c["vaga"] else (0, 0, 255)
        cv2.rectangle(img, (x0, y0), (x1, y1), cor, 2)
        cv2.circle(img, (int(c["base"][0]), int(c["base"][1])), 4, (0, 0, 255), -1)
        if c["vaga"]:
            cv2.putText(img, c["vaga"], (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return img


# ============================================================
# AVALIAÇÃO NOS QUADROS ANOTADOS
# ============================================================

def avaliar(cfg, quadro_ref, modelo, p, split, salvar_exemplos=0, verbose=True):
    imagens = carregar_imagens()
    deslocamentos = deslocamentos_por_video(cfg, quadro_ref)
    ancoras = anc.carregar_ancoras()
    ids = [v["id"] for v in cfg["vagas"]]
    caudas = caudas_alinhadas(cfg, quadro_ref, splits=(split,))
    vagas_gt = anc.atribuir_por_quadro(ancoras, cfg, caudas)

    por_imagem = {}
    for c, v in zip(caudas, vagas_gt):
        por_imagem.setdefault(c["filename"], []).append((c, v))

    linhas = []
    detectores = {}
    contagem = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    caudas_cont = {"tp": 0, "fp": 0, "fn": 0}
    caudas_periodo = {}
    por_periodo = {}
    por_vaga = {v: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for v in ids}

    for k, (nome, lista) in enumerate(sorted(por_imagem.items())):
        video = lista[0][0]["video"]
        dx, dy, _ = deslocamentos[video]
        img = ler_imagem(PASTA_IMAGENS / nome)
        if video not in detectores:
            cfg_v = regioes.deslocar_configuracao(cfg, dx, dy)
            detectores[video] = Detector(cfg_v, anc.deslocar_ancoras(ancoras, dx, dy),
                                         modelo, p, img.shape)
        det = detectores[video]
        caudas_det, info = det.detectar(img, devolver_mascara=True)

        ocupadas_gt = {v for _, v in lista if v}
        ocupadas_pred = {c["vaga"] for c in caudas_det if c["vaga"]}
        periodo = imagens.get(nome, {}).get("period", "")

        # nível de cauda: detecção certa se o centro dela cai numa caixa anotada
        # (uma detecção por caixa); só contam as caixas dentro da região das vagas
        caixas_gt = []
        for c, _ in lista:
            bx0, by0, bx1, by1 = c["caixa"]
            cx, cy = int((bx0 + bx1) / 2 + dx), int((by0 + by1) / 2 + dy)
            if 0 <= cy < det.regiao.shape[0] and 0 <= cx < det.regiao.shape[1] and det.regiao[cy, cx]:
                caixas_gt.append((bx0 + dx - 4, by0 + dy - 4, bx1 + dx + 4, by1 + dy + 4))
        usadas = set()
        cont_c = caudas_periodo.setdefault(periodo, {"tp": 0, "fp": 0, "fn": 0})
        for cd in caudas_det:
            x, y = cd["centro"]
            achou = next((i for i, (a0, b0, a1, b1) in enumerate(caixas_gt)
                          if i not in usadas and a0 <= x <= a1 and b0 <= y <= b1), None)
            if achou is None:
                caudas_cont["fp"] += 1; cont_c["fp"] += 1
            else:
                usadas.add(achou); caudas_cont["tp"] += 1; cont_c["tp"] += 1
        caudas_cont["fn"] += len(caixas_gt) - len(usadas)
        cont_c["fn"] += len(caixas_gt) - len(usadas)
        cont_p = por_periodo.setdefault(periodo, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        for v in ids:
            g, pr = v in ocupadas_gt, v in ocupadas_pred
            chave = "tp" if g and pr else "fp" if pr else "fn" if g else "tn"
            contagem[chave] += 1
            cont_p[chave] += 1
            por_vaga[v][chave] += 1
        linhas.append([nome, periodo, " ".join(sorted(ocupadas_gt)), " ".join(sorted(ocupadas_pred))])

        if k < salvar_exemplos:
            PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
            figura = desenhar_deteccoes(img, det.cfg, caudas_det, info)
            for c, v in lista:
                bx0, by0, bx1, by1 = [int(t) for t in c["caixa"]]
                cv2.rectangle(figura, (bx0 + int(dx), by0 + int(dy)), (bx1 + int(dx), by1 + int(dy)),
                              (255, 255, 255), 1)
            salvar_imagem(PASTA_RESULTADOS / f"exemplo_{split}_{k:02d}.jpg", figura)

    def metricas(c):
        total = sum(c.values())
        acc = (c["tp"] + c["tn"]) / total if total else 0
        prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0
        rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        return acc, prec, rec, f1

    def metricas_caudas(c):
        prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0
        rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        return prec, rec, f1

    resultado = {"caudas": metricas_caudas(caudas_cont),
                 "caudas_periodo": {k: metricas_caudas(v) for k, v in caudas_periodo.items()},
                 "geral": metricas(contagem),
                 "periodo": {k: metricas(v) for k, v in por_periodo.items()},
                 "vaga": {k: metricas(v) for k, v in por_vaga.items()},
                 "quadros": len(por_imagem)}
    if verbose:
        print(f"\n{split}: {len(por_imagem)} quadros")
        pc, rc, fc = resultado["caudas"]
        print(f"  caudas    precisão {pc:.3f}  revocação {rc:.3f}  F1 {fc:.3f}   "
              + "  ".join(f"[{k}: F1 {v[2]:.3f}]" for k, v in sorted(resultado["caudas_periodo"].items())))
        acc, prec, rec, f1 = resultado["geral"]
        print(f"  vagas ({len(ids)} por quadro):")
        print(f"  geral     acurácia {acc:.3f}  precisão {prec:.3f}  revocação {rec:.3f}  F1 {f1:.3f}")
        for per, (a, pr, r, f) in sorted(resultado["periodo"].items()):
            print(f"  {per or '?':9s} acurácia {a:.3f}  precisão {pr:.3f}  revocação {r:.3f}  F1 {f:.3f}")
        print("  por vaga: " + "  ".join(f"{v} {resultado['vaga'][v][0]:.2f}" for v in ids))
        PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
        with open(PASTA_RESULTADOS / f"quadros_{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["imagem", "periodo", "vagas_ocupadas_gabarito", "vagas_ocupadas_detectadas"])
            w.writerows(linhas)
    return resultado


def main():
    parser = argparse.ArgumentParser(description="Detecção de ocupação das vagas.")
    parser.add_argument("acao", choices=["treinar", "ajustar", "avaliar"])
    args = parser.parse_args()

    cfg = regioes.carregar()
    quadro_ref = ler_imagem(RAIZ / cfg["referencia"]["imagem"])
    p = carregar_parametros()

    if args.acao == "treinar":
        prob, altura, n_cauda, n_fundo, n_img = treinar_modelo(cfg, quadro_ref, p)
        CAMINHO_MODELO.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CAMINHO_MODELO, prob=prob, altura=altura)
        print(f"Modelo de cor treinado com {n_img} quadros: {n_cauda} pixels de cauda e "
              f"{n_fundo} de fundo. Salvo em {CAMINHO_MODELO.relative_to(RAIZ)}")
        print(f"Altura esperada da cauda: {altura[0]:.3f} * y_base + {altura[1]:.1f} px "
              f"(V1, y=540: {altura[0]*540+altura[1]:.0f} px; V8, y=343: {altura[0]*343+altura[1]:.0f} px)")
        PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
        tabela = cv2.resize((np.clip(prob, 0, 1) * 255).astype(np.uint8), (p["bins_s"] * 12, p["bins_h"] * 12),
                            interpolation=cv2.INTER_NEAREST)
        salvar_imagem(PASTA_RESULTADOS / "modelo_cor_HxS.png", cv2.applyColorMap(tabela, cv2.COLORMAP_VIRIDIS))
        return

    modelo = carregar_modelo()

    if args.acao == "ajustar":
        print("Ajuste na VALIDAÇÃO (vídeo 14/08), pelo F1 da detecção de caudas.")
        print("Linhas: limiar de P(cauda); colunas: fração mínima da altura esperada.\n")
        fracoes = (0.3, 0.45, 0.6, 0.75)
        melhor = None
        for limiar in (0.4, 0.5, 0.6, 0.7, 0.8):
            valores = []
            for frac in fracoes:
                pp = dict(p, limiar=limiar, frac_altura=frac)
                r = avaliar(cfg, quadro_ref, modelo, pp, "val", verbose=False)
                f1 = r["caudas"][2]
                valores.append(f"{f1:.3f}")
                if melhor is None or f1 > melhor[0]:
                    melhor = (f1, limiar, frac)
            print(f"  limiar {limiar:.1f}:  F1 = " + "  ".join(valores))
        print("  (colunas: " + ", ".join(str(f) for f in fracoes) + ")")
        f1, limiar, frac = melhor
        CAMINHO_PARAMETROS.write_text(json.dumps({"limiar": limiar, "frac_altura": frac}, indent=1),
                                      encoding="utf-8")
        print(f"\nMelhor na validação: limiar {limiar}, fração da altura {frac} (F1 {f1:.3f}). "
              f"Salvo em {CAMINHO_PARAMETROS.relative_to(RAIZ)}")
        return

    if args.acao == "avaliar":
        for split in ("train", "val", "test"):
            avaliar(cfg, quadro_ref, modelo, p, split, salvar_exemplos=6 if split == "test" else 0)


if __name__ == "__main__":
    main()
