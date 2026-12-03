"""
Visualização integrada do projeto: o vídeo com o estado de cada vaga, a vista
de cima e os contadores de chegadas e saídas por companhia. Gera um vídeo
acelerado com um quadro a cada `passo` segundos do original (10 s -> 100x).

Usa as observações salvas por vagas/eventos.py; rode ele antes no mesmo trecho:

    python -m vagas.eventos --video video1BQ --inicio 01:34:00 --fim 03:34:00
    python app.py --video video1BQ --inicio 01:34:00 --fim 03:34:00

    --mostrar    abre uma janela enquanto gera (espaço pausa, q para)
    --fps 10     quadros por segundo do vídeo gerado

Saída em experiments/app/: <video>_<inicio>-<fim>.mp4 e alguns quadros .jpg
(a pasta fica fora do git; o vídeo é grande e dá para gerar de novo).
A vista de cima usa config/vista_cima.json (geometria/marcar_vista.py); sem
ele, aparece uma vista esquemática.
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from cv.video import LeitorVideo, _caminho_para_opencv, hms_para_segundos, salvar_imagem, segundos_para_hms
from geometria.vista_cima import CORES_BGR, VistaCima, _texto, vista_esquematica
from vagas import eventos
from vagas.definir_regioes import encontrar_video

PASTA_SAIDA = RAIZ / "experiments" / "app"
ALTURA_PAINEL = 540
LARGURA_CAMERA = 960
ALTURA_RODAPE = 130
FUNDO = (32, 32, 32)


def desenhar_camera(quadro, cfg_video, estados, caudas):
    """Quadro com as vagas pintadas pela companhia e as caudas detectadas."""
    camada = quadro.copy()
    for vaga in cfg_video["vagas"]:
        cia = estados.get(vaga["id"], "")
        if cia:
            pts = np.round(np.array(vaga["pontos"])).astype(np.int32)
            cv2.fillPoly(camada, [pts], CORES_BGR.get(cia, CORES_BGR["?"]))
    img = cv2.addWeighted(camada, 0.3, quadro, 0.7, 0)
    for c in caudas:
        x0, y0, x1, y1 = [int(round(v)) for v in c["caixa"]]
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1, cv2.LINE_AA)
    for vaga in cfg_video["vagas"]:
        cia = estados.get(vaga["id"], "")
        pts = np.round(np.array(vaga["pontos"])).astype(np.int32)
        cv2.polylines(img, [pts], True, CORES_BGR.get(cia, CORES_BGR["?"]) if cia else (230, 230, 230),
                      2 if cia else 1, cv2.LINE_AA)
        _texto(img, vaga["id"], (pts[:, 0].mean(), pts[:, 1].min() - 10), 0.6)
    return cv2.resize(img, (LARGURA_CAMERA, ALTURA_PAINEL), interpolation=cv2.INTER_AREA)


def desenhar_rodape(largura, relogio, data, chegadas, saidas, ocupadas, n_vagas):
    img = np.full((ALTURA_RODAPE, largura, 3), FUNDO, np.uint8)
    cv2.putText(img, relogio, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
    for k, parte in enumerate(data.split("  -  ") if data else []):
        cv2.putText(img, parte, (22, 92 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    x0 = 300
    linhas = (("Chegadas", chegadas), ("Saidas", saidas), ("Ocupadas agora", ocupadas))
    cv2.putText(img, "GOL      LATAM    AZUL     OUTRA    total", (x0 + 170, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    for k, (nome, cont) in enumerate(linhas):
        y = 56 + 30 * k
        cv2.putText(img, nome, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        total = 0
        for j, cia in enumerate(eventos.COMPANHIAS):
            x = x0 + 170 + 72 * j
            cv2.rectangle(img, (x, y - 12), (x + 12, y), CORES_BGR[cia], -1)
            cv2.putText(img, str(cont.get(cia, 0)), (x + 18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            total += cont.get(cia, 0)
        extra = f"{total} de {n_vagas}" if nome.startswith("Ocupadas") else str(total)
        cv2.putText(img, extra, (x0 + 170 + 72 * 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    x1 = x0 + 170 + 72 * 5 + 40
    for k, linha in enumerate(("Contagem desde o inicio do trecho.",
                               "Deteccao classica: cor HSV, morfologia,",
                               "componentes conexos e histerese no tempo;",
                               "companhia por histograma de cor + k-NN.")):
        cv2.putText(img, linha, (x1, 30 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    return img


def data_do_video(nome):
    curto = eventos.nome_curto(nome)
    partes = curto.split("-")
    if len(partes) == 3 and all(p.isdigit() for p in partes):
        return f"{partes[0]}/{partes[1]}/20{partes[2]}  -  Congonhas, camera 2"
    return "Congonhas, camera 2"


def main():
    parser = argparse.ArgumentParser(description="Vídeo com vagas, vista de cima e contadores.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--inicio", default=None, help="tempo inicial no vídeo (padrão: início das observações)")
    parser.add_argument("--fim", default=None, help="tempo final no vídeo (padrão: fim das observações)")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--mostrar", action="store_true")
    parser.add_argument("--quadros", type=int, default=4, help="quantos quadros salvar também como imagem")
    args = parser.parse_args()

    video = encontrar_video(args.video)
    inicio = hms_para_segundos(args.inicio) if args.inicio else None
    fim = hms_para_segundos(args.fim) if args.fim else None
    todas_obs = eventos.carregar_observacoes(video.name)
    p = eventos.carregar_parametros()
    # filtra tudo o que foi observado e depois recorta o trecho (sem efeito de borda)
    todas, estados_todos = eventos.extrair_eventos(todas_obs, p)
    obs, ocupacoes, estados = eventos.recortar_trecho(todas_obs, todas, estados_todos, inicio, fim)
    lista = eventos.lista_de_eventos(ocupacoes)
    hora0 = obs.get("hora0")

    leitor = LeitorVideo(video)
    observador = eventos.Observador(leitor)
    vista = VistaCima(altura=ALTURA_PAINEL) if VistaCima.disponivel() else None
    if vista is None:
        print("Sem config/vista_cima.json: usando a vista esquemática (marque com geometria/marcar_vista.py).")

    curto = eventos.nome_curto(video.name)
    tempos = obs["tempos"]
    nome = f"{curto}_{segundos_para_hms(tempos[0]).replace(':', '')}-{segundos_para_hms(tempos[-1]).replace(':', '')}"
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    caminho_video = PASTA_SAIDA / f"{nome}.mp4"
    escritor = None
    salvar_em = set(np.linspace(0, len(tempos) - 1, args.quadros).round().astype(int)) if args.quadros else set()

    print(f"Gerando {len(tempos)} quadros de {video.name} ({segundos_para_hms(tempos[0])} a "
          f"{segundos_para_hms(tempos[-1])}), {args.fps:.0f} quadros/s.")
    t0 = time.perf_counter()
    try:
        for i, t in enumerate(tempos):
            quadro = leitor.quadro_em(t)
            if quadro is None:
                break
            agora = {v: estados[v][i] for v in obs["ids"]}
            caudas = observador.observar(quadro)
            painel_cam = desenhar_camera(quadro, observador.cfg, agora, caudas)
            if vista is not None:
                painel_cima = vista.desenhar(agora, quadro, observador.cfg, observador.dx, observador.dy)
            else:
                painel_cima = vista_esquematica(agora, obs["ids"], 420, ALTURA_PAINEL)
            topo = np.hstack([painel_cam, painel_cima])

            ja = [e for e in lista if e["t"] <= t + 1e-6]
            chegadas = Counter(e["companhia"] for e in ja if e["tipo"] == "chegada")
            saidas = Counter(e["companhia"] for e in ja if e["tipo"] == "saida")
            ocupadas = Counter(c for c in agora.values() if c)
            rodape = desenhar_rodape(topo.shape[1], eventos.relogio(t, hora0), data_do_video(video.name),
                                     chegadas, saidas, ocupadas, len(obs["ids"]))
            tela = np.vstack([topo, rodape])

            if escritor is None:
                altura, largura = tela.shape[:2]
                escritor = cv2.VideoWriter(_caminho_para_opencv(caminho_video),
                                           cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (largura, altura))
                if not escritor.isOpened():
                    raise SystemExit(f"Não foi possível criar {caminho_video}")
            escritor.write(tela)
            if i in salvar_em:
                salvar_imagem(PASTA_SAIDA / f"{nome}_{segundos_para_hms(t).replace(':', '')}.jpg", tela)
            if args.mostrar:
                cv2.imshow("Congonhas - vagas", tela)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla == ord(" "):
                    tecla = cv2.waitKey(0) & 0xFF
                if tecla in (ord("q"), 27):
                    break
            if (i + 1) % 60 == 0:
                vel = (i + 1) / (time.perf_counter() - t0)
                print(f"  {segundos_para_hms(t)}  {i + 1}/{len(tempos)} quadros ({vel:.1f} quadros/s)", flush=True)
    finally:
        leitor.fechar()
        if escritor is not None:
            escritor.release()
        if args.mostrar:
            cv2.destroyAllWindows()
    print(f"Salvo: {caminho_video.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
