"""
Passo a passo de como a pipeline clássica enxerga UM quadro, e o que o YOLO26s
vê no mesmo quadro. Serve para a apresentação e para o relatório.

    python demo_passo_a_passo.py --video video1BQ --tempo 02:00:00
    python demo_passo_a_passo.py --video video1BQ --tempo 02:00:00 --mostrar
    python demo_passo_a_passo.py --video video1BQ --tempo 02:00:00 --yolo

--tempo é o tempo dentro do vídeo (no video1BQ, 02:00:00 é 10:26 no relógio da live).

Etapas (as mesmas contas do vagas/ocupacao.py e do classificacao/hsv_knn.py):
  1. quadro: a área das vagas, com os polígonos já alinhados a este vídeo
  2. probabilidade: P(cauda | H, S) de cada pixel, lida na tabela de cor
     (retroprojeção de histograma)
  3. limiar: P >= limiar, V >= v_min e dentro da região das vagas
  4. morfologia: abertura (tira pontinhos) e fechamento (junta as partes da cauda)
  5. componentes: cada mancha conexa de uma cor; em cinza as descartadas por área
     pequena ou por altura menor que a esperada naquela profundidade da imagem
  6. clássico: as caudas aceitas, a vaga de cada uma (âncora mais próxima) e a
     companhia (histograma HSV + k-NN)
  7. yolo (com --yolo): caixas e classes do YOLO26s, com a vaga pelas mesmas âncoras

Saída em experiments/demo/<video>_<hhmmss>/: um PNG por etapa (recortado na área das
vagas), painel.png com as 6 etapas, o quadro inteiro com as caudas do clássico (e do
YOLO, com --yolo) e classico_vs_yolo.png, os dois lado a lado.
--mostrar abre uma janela por etapa: qualquer tecla avança, q sai.
O --yolo precisa do ultralytics e dos pesos em experiments/yolo_001_baseline3/weights/best.pt.
"""

import argparse
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from cv import filtros
from cv.componentes import estatisticas, rotular
from cv.video import LeitorVideo, hms_para_segundos, salvar_imagem, segundos_para_hms
from geometria.vista_cima import CORES_BGR
from vagas import eventos, ocupacao
from vagas import ancoras as anc
from vagas.definir_regioes import encontrar_video

PASTA_SAIDA = RAIZ / "experiments" / "demo"
PESOS_YOLO = RAIZ / "experiments" / "yolo_001_baseline3" / "weights" / "best.pt"
AMARELO, VERMELHO, CIANO, CINZA = (0, 230, 255), (60, 60, 235), (235, 200, 0), (150, 150, 150)
CORES_MANCHAS = [(0, 200, 255), (255, 120, 0), (80, 220, 80), (220, 80, 220), (0, 120, 255),
                 (255, 220, 60), (60, 160, 255), (200, 255, 120), (255, 90, 160), (120, 200, 255)]
TITULOS = {
    "1_quadro": "1. Quadro e vagas alinhadas",
    "2_probabilidade": "2. Retroprojeção: P(cauda | H, S)",
    "3_limiar": "3. Limiar: P ≥ {limiar:.1f} e V ≥ {v_min}",
    "4_morfologia": "4. Abertura {abrir} e fechamento {fechar}",
    "5_componentes": "5. Componentes conexos e filtro de altura",
    "6_classico": "6. Vaga (âncoras) e companhia (HSV + k-NN)",
}


# ============================================================
# AS CONTAS
# ============================================================

def etapas_classicas(observador, quadro):
    """Refaz, etapa por etapa, as contas do Detector.detectar e devolve cada etapa."""
    det = observador.detector
    p = det.p
    x0, y0, x1, y1 = det.caixa
    recorte = quadro[y0:y1, x0:x1]
    regiao = det.regiao[y0:y1, x0:x1]

    hsv = filtros.bgr_para_hsv(recorte)
    ih, is_ = ocupacao._indices_hs(hsv, p)
    prob = det.modelo["prob"][ih, is_]
    limiar = (prob >= p["limiar"]) & (hsv[..., 2] >= p["v_min"]) & regiao
    aberta = filtros.abrir(limiar, p["abrir"]) if p["abrir"] > 1 else limiar
    fechada = filtros.fechar(aberta, p["fechar"]) if p["fechar"] > 1 else aberta

    rot, n = rotular(fechada)
    aceitas, descartadas = [], []
    for e in estatisticas(rot, n):
        altura = e["caixa"][3] - e["caixa"][1] + 1
        esperada = ocupacao.altura_esperada(det.modelo, e["base"][1] + y0 - det.dy)
        if e["area"] < p["area_min"]:
            descartadas.append((e, "área pequena"))
        elif altura < p["frac_altura"] * esperada:
            descartadas.append((e, "baixa demais"))
        else:
            aceitas.append(e)

    # o caminho de verdade (o mesmo dos eventos), com vaga e companhia
    caudas = observador.observar(quadro)
    if len(caudas) != len(aceitas):
        print(f"Aviso: o passo a passo achou {len(aceitas)} manchas e o detector {len(caudas)}.")
    return {"caixa": det.caixa, "p": p, "recorte": recorte, "regiao": regiao, "prob": prob,
            "limiar": limiar, "aberta": aberta, "fechada": fechada, "rot": rot,
            "aceitas": aceitas, "descartadas": descartadas, "caudas": caudas}


def deteccoes_yolo(observador, quadro, pesos, conf=0.25, imgsz=960):
    """Caixas do YOLO26s no quadro, com a vaga pelas mesmas âncoras da pipeline clássica."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("O ultralytics não está instalado neste ambiente; pulando o YOLO.")
        return None
    if not Path(pesos).exists():
        print(f"Pesos do YOLO não encontrados em {pesos}; pulando o YOLO.")
        return None
    from comparar_yolo_eventos import MAPA_CLASSES

    modelo = YOLO(str(pesos))
    res = modelo.predict(quadro, imgsz=imgsz, conf=conf, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    caixas = res.boxes.xyxy.cpu().numpy()
    classes = res.boxes.cls.int().cpu().tolist()
    confs = res.boxes.conf.cpu().numpy().tolist()
    centros = np.column_stack([(caixas[:, 0] + caixas[:, 2]) / 2, (caixas[:, 1] + caixas[:, 3]) / 2])
    bases = np.column_stack([(caixas[:, 0] + caixas[:, 2]) / 2, caixas[:, 3]])
    cand = anc.candidatos(observador.cfg, centros)
    vagas = anc.atribuir(observador.detector.ancoras, observador.ids, cand, bases)
    return [{"caixa": tuple(float(v) for v in c), "vaga": v,
             "companhia": MAPA_CLASSES.get(str(modelo.names[k]).lower(), "outra"), "conf": cf}
            for c, k, cf, v in zip(caixas, classes, confs, vagas)]


# ============================================================
# AS IMAGENS
# ============================================================

def sem_acentos(texto):
    """Para títulos de janela do OpenCV, que não mostram acentos."""
    texto = texto.replace("≥", ">=")
    return "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))


def desenhar_vagas(quadro, cfg):
    """Só os polígonos das vagas, com o nome de cada uma (sem os overlays e as áreas estáticas)."""
    img = quadro.copy()
    for vaga in cfg["vagas"]:
        pts = np.round(np.asarray(vaga["pontos"])).astype(np.int32)
        cv2.polylines(img, [pts], True, (235, 235, 235), 1, cv2.LINE_AA)
        x, y = int(pts[:, 0].mean()), int(pts[:, 1].min()) - 5
        cv2.putText(img, vaga["id"], (x - 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, vaga["id"], (x - 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def escurecer(img, fator=0.35):
    return (img.astype(np.float32) * fator).astype(np.uint8)


def caixa_com_rotulo(img, caixa, cor, texto, deslocamento=(0, 0)):
    dx, dy = deslocamento
    x0, y0, x1, y1 = [int(round(v)) for v in caixa]
    x0, x1, y0, y1 = x0 - dx, x1 - dx, y0 - dy, y1 - dy
    cv2.rectangle(img, (x0, y0), (x1, y1), cor, 2, cv2.LINE_AA)
    if texto:
        (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = y0 - 4 if y0 - h - 6 > 0 else y1 + h + 4
        cv2.rectangle(img, (x0, ty - h - 3), (x0 + w + 4, ty + 3), cor, -1)
        cv2.putText(img, texto, (x0 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)


def imagens_classicas(quadro, observador, e):
    """Uma imagem por etapa, recortada na área das vagas (as etapas 2 a 5 só existem ali)."""
    x0, y0, x1, y1 = e["caixa"]
    img = {"1_quadro": desenhar_vagas(quadro, observador.cfg)[y0:y1, x0:x1].copy()}

    mapa = cv2.applyColorMap((np.clip(e["prob"], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    mapa[~e["regiao"]] = escurecer(mapa[~e["regiao"]], 0.25)
    img["2_probabilidade"] = mapa

    base = escurecer(e["recorte"])
    lim = base.copy()
    lim[e["limiar"]] = AMARELO
    img["3_limiar"] = lim

    morf = base.copy()
    morf[e["fechada"]] = AMARELO
    morf[e["limiar"] & ~e["aberta"]] = VERMELHO        # a abertura tirou
    morf[e["fechada"] & ~e["aberta"]] = CIANO          # o fechamento juntou
    img["4_morfologia"] = morf

    comp = base.copy()
    for d, _ in e["descartadas"]:
        comp[e["rot"] == d["rotulo"]] = CINZA
    for i, a in enumerate(e["aceitas"]):
        cor = CORES_MANCHAS[i % len(CORES_MANCHAS)]
        comp[e["rot"] == a["rotulo"]] = cor
        caixa_com_rotulo(comp, a["caixa"], cor, f"{a['area']} px")
    img["5_componentes"] = comp

    final = e["recorte"].copy()
    for c in e["caudas"]:
        cor = CORES_BGR.get(c.get("companhia", "?"), CORES_BGR["?"]) if c["vaga"] else CINZA
        texto = f"{c['vaga']} {c.get('companhia', '?').upper()}" if c["vaga"] else "fora das vagas"
        caixa_com_rotulo(final, c["caixa"], cor, texto, (x0, y0))
    img["6_classico"] = final
    return img


def quadro_inteiro(quadro, observador, deteccoes, com_confianca=False):
    img = desenhar_vagas(quadro, observador.cfg)
    for c in deteccoes:
        # cauda que não caiu em nenhuma vaga (avião taxiando, outro píer): em cinza
        cor = CORES_BGR.get(c["companhia"], CORES_BGR["?"]) if c["vaga"] else CINZA
        texto = f"{c['vaga'] or 'fora'} {c['companhia'].upper()}"
        if com_confianca:
            texto += f" {c['conf']:.2f}"
        caixa_com_rotulo(img, c["caixa"], cor, texto)
    return img


def painel(img, p, titulo, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chaves = list(TITULOS)
    altura, largura = img[chaves[0]].shape[:2]
    fig, eixos = plt.subplots(2, 3, figsize=(18, 18 * altura / largura * 2 / 3 + 1.2))
    for ax, k in zip(eixos.ravel(), chaves):
        ax.imshow(cv2.cvtColor(img[k], cv2.COLOR_BGR2RGB))
        ax.set_title(TITULOS[k].format(**p), loc="left", fontsize=12)
        ax.axis("off")
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    fig.savefig(caminho, dpi=110)
    plt.close(fig)


def lado_a_lado(classico, yolo, titulo, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(1, 2, figsize=(20, 6.4))
    for ax, im, t in zip(eixos, (classico, yolo),
                         ("Clássico: cor HSV, morfologia, componentes, k-NN", "YOLO26s com ajuste fino")):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t, loc="left", fontsize=12)
        ax.axis("off")
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    fig.savefig(caminho, dpi=110)
    plt.close(fig)


def mostrar_janelas(imagens):
    for i, (nome, im) in enumerate(imagens):
        escala = min(1.6, 1500 / im.shape[1])
        janela = f"{i + 1}/{len(imagens)} {nome} - qualquer tecla avanca, q sai"
        cv2.imshow(janela, cv2.resize(im, None, fx=escala, fy=escala, interpolation=cv2.INTER_LINEAR))
        tecla = cv2.waitKey(0) & 0xFF
        cv2.destroyWindow(janela)
        if tecla in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


# ============================================================
# LINHA DE COMANDO
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Passo a passo da detecção clássica (e do YOLO) num quadro.")
    parser.add_argument("--video", default="video1BQ", help="caminho ou parte do nome (padrão: video1BQ)")
    parser.add_argument("--tempo", default="02:00:00", help="tempo no vídeo, hh:mm:ss (padrão: 02:00:00)")
    parser.add_argument("--yolo", action="store_true", help="roda também o YOLO26s no mesmo quadro")
    parser.add_argument("--pesos", default=str(PESOS_YOLO), help="pesos do YOLO (best.pt)")
    parser.add_argument("--mostrar", action="store_true", help="abre uma janela por etapa")
    args = parser.parse_args()

    video = encontrar_video(args.video)
    t = hms_para_segundos(args.tempo)
    leitor = LeitorVideo(video)
    try:
        observador = eventos.Observador(leitor)
        quadro = leitor.quadro_em(t)
    finally:
        leitor.fechar()
    if quadro is None:
        raise SystemExit("Não deu para ler esse tempo do vídeo.")

    curto = eventos.nome_curto(video.name)
    hora = eventos.relogio(t, eventos.hora_inicial_do_video(video.name))
    pasta = PASTA_SAIDA / f"{curto}_{segundos_para_hms(t).replace(':', '')}"
    titulo = f"{curto}, {segundos_para_hms(t)} do vídeo ({hora[:5]} no relógio da live)"
    print(f"{titulo}. Alinhamento: dx={observador.dx:+.1f} dy={observador.dy:+.1f}")

    e = etapas_classicas(observador, quadro)
    img = imagens_classicas(quadro, observador, e)
    for nome, im in img.items():
        salvar_imagem(pasta / f"{nome}.png", im)
    painel(img, e["p"], f"Pipeline clássica passo a passo: {titulo}", pasta / "painel.png")

    regiao = int(e["regiao"].sum())
    print(f"  2. pixels na região das vagas: {regiao}")
    print(f"  3. acima do limiar: {int(e['limiar'].sum())}")
    print(f"  4. depois da abertura: {int(e['aberta'].sum())}; depois do fechamento: {int(e['fechada'].sum())}")
    print(f"  5. componentes: {len(e['aceitas']) + len(e['descartadas'])} "
          f"({len(e['aceitas'])} aceitos; descartados: "
          + (", ".join(motivo for _, motivo in e["descartadas"]) or "nenhum") + ")")
    print("  6. caudas: " + (", ".join(f"{c['vaga'] or 'fora das vagas'} {c['companhia'].upper()}"
                                        for c in e["caudas"]) or "nenhuma"))

    classico = quadro_inteiro(quadro, observador, [dict(c) for c in e["caudas"]])
    salvar_imagem(pasta / "6_classico_quadro_inteiro.jpg", classico)
    janelas = [(TITULOS[k].split(". ", 1)[1], im) for k, im in img.items()]

    if args.yolo:
        yolo = deteccoes_yolo(observador, quadro, Path(args.pesos))
        if yolo is not None:
            print("  YOLO26s: " + (", ".join(f"{c['vaga'] or 'fora das vagas'} {c['companhia'].upper()} {c['conf']:.2f}"
                                            for c in yolo) or "nenhuma caixa"))
            img_yolo = quadro_inteiro(quadro, observador, yolo, com_confianca=True)
            salvar_imagem(pasta / "7_yolo_quadro_inteiro.jpg", img_yolo)
            lado_a_lado(classico, img_yolo, titulo, pasta / "classico_vs_yolo.png")
            janelas += [("Classico", classico), ("YOLO26s", img_yolo)]

    print(f"Salvo em {pasta.relative_to(RAIZ)}")
    if args.mostrar:
        mostrar_janelas([(sem_acentos(n), im) for n, im in janelas])


if __name__ == "__main__":
    main()
