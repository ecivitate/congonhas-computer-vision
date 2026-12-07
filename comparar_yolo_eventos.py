"""
Comparação justa entre a pipeline CLÁSSICA e o YOLO26s nos eventos de chegada/saída.

Mantém idênticos:
  - as amostras do vídeo (a cada 10 s);
  - o alinhamento espacial (correlação de fase) e as âncoras das vagas V1–V8;
  - o verificador de overlays dinâmicos (NCC);
  - a mediana móvel (50 s), histerese (3 min / 2 min) e voto majoritário;
  - a avaliação contra o gabarito manual (anotacoes/ocupacao_<video>.json).

A única troca é o bloco de detecção + classificação por quadro:
  - Clássico: retroprojeção HSV + morfologia + componentes conexos + HSV/k-NN.
  - YOLO:     caixas e classes do best.pt (tail_gol, tail_latam, tail_azul, tail_other).

Uso (a partir da raiz do repositório):

    python comparar_yolo_eventos.py --video video1BQ
    python comparar_yolo_eventos.py --video video1BQ --reusar
    python comparar_yolo_eventos.py --video 30-07 --weights experiments/yolo_001_baseline3/best.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from cv.video import LeitorVideo, hms_para_segundos, ler_imagem, segundos_para_hms
from geometria.registro import obter_deslocamento
from vagas import ancoras as anc, eventos, overlays, regioes
from vagas.definir_regioes import encontrar_video

PASTA_SAIDA = RAIZ / "experiments" / "eventos"
PESOS_PADRAO = [
    RAIZ / "experiments" / "yolo_001_baseline3" / "best.pt",
    RAIZ / "experiments" / "yolo_001_baseline3" / "weights" / "best.pt",
]
MAPA_CLASSES = {
    "tail_gol": "gol",
    "tail_latam": "latam",
    "tail_azul": "azul",
    "tail_other": "outra",
    "gol": "gol",
    "latam": "latam",
    "azul": "azul",
    "other": "outra",
    "outra": "outra",
}


def localizar_pesos(caminho_arg):
    if caminho_arg:
        p = Path(caminho_arg)
        if not p.is_absolute():
            p = RAIZ / p
        if not p.exists():
            raise SystemExit(f"Pesos do YOLO não encontrados em: {p}")
        return p
    for p in PESOS_PADRAO:
        if p.exists():
            return p
    raise SystemExit("Não encontrei best.pt em experiments/yolo_001_baseline3/. Use --weights <caminho>.")


def observar_com_yolo(video, pesos, inicio, fim, passo, conf=0.25, imgsz=960):
    from ultralytics import YOLO

    modelo = YOLO(str(pesos))
    leitor = LeitorVideo(video)
    cfg_ref = regioes.carregar()
    quadro_ref = ler_imagem(RAIZ / cfg_ref["referencia"]["imagem"])
    ids = [v["id"] for v in cfg_ref["vagas"]]

    dx, dy, pico = obter_deslocamento(leitor, quadro_ref, cfg_ref)
    cfg_video = regioes.deslocar_configuracao(cfg_ref, dx, dy)
    ancoras_video = anc.deslocar_ancoras(anc.carregar_ancoras(), dx, dy)
    verificador = overlays.Verificador(cfg_video, (leitor.altura, leitor.largura, 3))

    inicio = max(0.0, inicio)
    fim = min(fim, leitor.duracao - 1.0)
    print(f"YOLO ({pesos.name}) em {video.name}: {segundos_para_hms(inicio)} -> {segundos_para_hms(fim)} "
          f"(passo {passo:.0f} s, conf>={conf}, imgsz={imgsz})")
    print(f"Alinhamento com a referência: dx={dx:.1f} dy={dy:.1f} (confiança {pico:.2f})")

    tempos, vistos = [], {v: [] for v in ids}
    n, t0 = 0, time.perf_counter()
    try:
        while inicio + n * passo <= fim + 1e-6:
            t = inicio + n * passo
            quadro = leitor.quadro_em(t)
            if quadro is None:
                break

            res = modelo.predict(quadro, imgsz=imgsz, conf=conf, verbose=False)[0]
            por_vaga = {}
            if res.boxes is not None and len(res.boxes) > 0:
                caixas = res.boxes.xyxy.cpu().numpy()
                classes = res.boxes.cls.int().cpu().tolist()
                centros_pts = np.column_stack([(caixas[:, 0] + caixas[:, 2]) / 2.0,
                                               (caixas[:, 1] + caixas[:, 3]) / 2.0])
                bases_pts = np.column_stack([(caixas[:, 0] + caixas[:, 2]) / 2.0, caixas[:, 3]])
                cand = anc.candidatos(cfg_video, centros_pts)
                vagas_atrib = anc.atribuir(ancoras_video, ids, cand, bases_pts)
                for vaga, cls_id in zip(vagas_atrib, classes):
                    if vaga is not None:
                        nome_cls = str(modelo.names[cls_id]).lower()
                        por_vaga[vaga] = MAPA_CLASSES.get(nome_cls, "outra")

            ocultas = verificador.encobertas(quadro)
            tempos.append(t)
            for v in ids:
                vistos[v].append(eventos.ENCOBERTA if v in ocultas else por_vaga.get(v, ""))

            n += 1
            if n % 60 == 0:
                decorrido = time.perf_counter() - t0
                faltam = max(0.0, (fim - t) / passo) * decorrido / n
                print(f"  {segundos_para_hms(t)}  {n} amostras, {decorrido / n:.2f} s/amostra, "
                      f"faltam ~{faltam / 60:.1f} min", flush=True)
    finally:
        leitor.fechar()

    return {
        "video": Path(video).name,
        "detector": "yolo",
        "pesos": str(pesos.relative_to(RAIZ)) if pesos.is_relative_to(RAIZ) else str(pesos),
        "conf": conf,
        "imgsz": imgsz,
        "inicio": inicio,
        "fim": fim,
        "passo": passo,
        "deslocamento": [dx, dy, pico],
        "hora0": eventos.hora_inicial_do_video(Path(video).name),
        "ids": ids,
        "tempos": tempos,
        "vistos": vistos,
        "segundos_por_amostra": (time.perf_counter() - t0) / max(n, 1),
    }


def resumir_avaliacao(obs, ocup, est, gab):
    geral = eventos.avaliar(obs, ocup, est, gab)
    v15 = eventos.avaliar(obs, ocup, est, gab, vagas=["V1", "V2", "V3", "V4", "V5"])
    v68 = eventos.avaliar(obs, ocup, est, gab, vagas=["V6", "V7", "V8"])
    por_vaga = {}
    for v in obs["ids"]:
        r = eventos.avaliar(obs, ocup, est, gab, vagas=[v])
        por_vaga[v] = {
            "acuracia": r["amostras"]["acuracia_filtrada"],
            "chegada": [r["chegada"]["certos"], r["chegada"]["gabarito"], r["chegada"]["detectados"]],
            "saida": [r["saida"]["certos"], r["saida"]["gabarito"], r["saida"]["detectados"]],
        }
    return {"geral": geral, "v1_v5": v15, "v6_v8": v68, "por_vaga": por_vaga,
            "segundos_por_amostra": obs.get("segundos_por_amostra")}


def imprimir_comparacao(nome, res_cl, res_yo):
    def fmt_prf(bloco):
        p, r, f = bloco["precisao_revocacao_f1"]
        return f"{bloco['certos']}/{bloco['gabarito']} (det {bloco['detectados']}) | F1={f:.2f}"

    def fmt_err(bloco):
        return f"{bloco['erro_medio_s']:.0f} s" if bloco["erro_medio_s"] is not None else "-"

    print(f"\n{'=' * 78}")
    print(f"COMPARAÇÃO CLÁSSICO vs. YOLO — {nome}")
    print(f"{'=' * 78}")
    print(f"{'Métrica':<36} | {'Clássico':<20} | {'YOLO26s':<20}")
    print("-" * 78)

    for rotulo, chave in [("Todas as vagas (V1–V8)", "geral"),
                          ("Frente (V1–V5)", "v1_v5"),
                          ("Fundo (V6–V8)", "v6_v8")]:
        c, y = res_cl[chave], res_yo[chave]
        print(f"{rotulo + ' — Acurácia':<36} | {c['amostras']['acuracia_filtrada']:<20.3f} | {y['amostras']['acuracia_filtrada']:<20.3f}")
        print(f"{'  Chegadas':<36} | {fmt_prf(c['chegada']):<20} | {fmt_prf(y['chegada']):<20}")
        print(f"{'  Saídas':<36} | {fmt_prf(c['saida']):<20} | {fmt_prf(y['saida']):<20}")
        print(f"{'  Erro médio (cheg / saída)':<36} | {(fmt_err(c['chegada']) + ' / ' + fmt_err(c['saida'])):<20} | {(fmt_err(y['chegada']) + ' / ' + fmt_err(y['saida'])):<20}")
        print("-" * 78)

    c_cia = res_cl["geral"]["amostras"]["companhia_por_ocupacao"]
    y_cia = res_yo["geral"]["amostras"]["companhia_por_ocupacao"]
    print(f"{'Companhia certa (por ocupação)':<36} | {c_cia:<20.1%} | {y_cia:<20.1%}")
    t_cl = f"{res_cl['segundos_por_amostra']:.2f} s/amostra" if res_cl["segundos_por_amostra"] else "-"
    t_yo = f"{res_yo['segundos_por_amostra']:.2f} s/amostra" if res_yo["segundos_por_amostra"] else "-"
    print(f"{'Tempo médio em CPU':<36} | {t_cl:<20} | {t_yo:<20}")

    print("\nAcurácia amostra a amostra por vaga (com filtro):")
    print(f"  {'Vaga':<6} {'Clássico':>10} {'YOLO':>10} {'Diferença':>10}")
    for v in res_cl["por_vaga"]:
        ac_c = res_cl["por_vaga"][v]["acuracia"]
        ac_y = res_yo["por_vaga"][v]["acuracia"]
        print(f"  {v:<6} {ac_c:10.3f} {ac_y:10.3f} {ac_y - ac_c:+10.3f}")


def main():
    parser = argparse.ArgumentParser(description="Compara a pipeline clássica com o YOLO26s nos eventos.")
    parser.add_argument("--video", default="video1BQ", help="vídeo (pedaço do nome; padrão: video1BQ)")
    parser.add_argument("--weights", default=None, help="caminho para best.pt")
    parser.add_argument("--inicio", default=None, help="início do trecho (padrão: 5 min antes do gabarito)")
    parser.add_argument("--fim", default=None, help="fim do trecho (padrão: 5 min depois do gabarito)")
    parser.add_argument("--passo", type=float, default=10.0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--reusar", action="store_true", help="reusa observacoes_yolo_<video>.json já salvo")
    args = parser.parse_args()

    video = encontrar_video(args.video)
    curto = eventos.nome_curto(video.name)
    gab = eventos.carregar_gabarito(video.name)
    if gab is None:
        raise SystemExit(f"Não há gabarito em anotacoes/ para {video.name}.")

    caminho_obs_yolo = PASTA_SAIDA / f"observacoes_yolo_{curto}.json"
    if args.reusar:
        if not caminho_obs_yolo.exists():
            raise SystemExit(f"Arquivo não encontrado: {caminho_obs_yolo.relative_to(RAIZ)}. Rode sem --reusar antes.")
        obs_yolo = json.loads(caminho_obs_yolo.read_text(encoding="utf-8"))
    else:
        pesos = localizar_pesos(args.weights)
        # 5 min de margem antes e depois do gabarito para evitar efeito de borda da histerese (3 min)
        inicio = hms_para_segundos(args.inicio) if args.inicio else max(0.0, gab["inicio"] - 300.0)
        fim = hms_para_segundos(args.fim) if args.fim else gab["fim"] + 300.0
        obs_yolo = observar_com_yolo(video, pesos, inicio, fim, args.passo, args.conf, args.imgsz)
        PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
        caminho_obs_yolo.write_text(json.dumps(obs_yolo, ensure_ascii=False), encoding="utf-8")
        print(f"Observações YOLO salvas em {caminho_obs_yolo.relative_to(RAIZ)}")

    obs_cl = eventos.carregar_observacoes(video.name)

    # Hora do relógio no início do vídeo: é o mesmo vídeo das observações clássicas,
    # então vale a mesma hora. Sem ela, a figura sai no tempo do vídeo (01:34 em vez de 10:00).
    if obs_yolo.get("hora0") is None:
        obs_yolo["hora0"] = obs_cl.get("hora0")
        if obs_yolo["hora0"] is None:
            obs_yolo["hora0"] = eventos.hora_inicial_do_video(video.name)
        if obs_yolo["hora0"] is not None:
            caminho_obs_yolo.write_text(json.dumps(obs_yolo, ensure_ascii=False), encoding="utf-8")

    p = eventos.carregar_parametros()
    ocup_yolo, est_yolo = eventos.extrair_eventos(obs_yolo, p)
    ocup_cl, est_cl = eventos.extrair_eventos(obs_cl, p)

    res_cl = resumir_avaliacao(obs_cl, ocup_cl, est_cl, gab)
    res_yo = resumir_avaliacao(obs_yolo, ocup_yolo, est_yolo, gab)

    imprimir_comparacao(curto, res_cl, res_yo)

    fig_path = PASTA_SAIDA / f"comparacao_yolo_{curto}.png"
    eventos.figura(obs_yolo, ocup_yolo, fig_path, gab=gab, titulo="YOLO26s x gabarito")
    json_path = PASTA_SAIDA / f"comparacao_classico_vs_yolo_{curto}.json"
    json_path.write_text(json.dumps({"classico": res_cl, "yolo": res_yo}, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"\nSalvos:")
    print(f"  - {fig_path.relative_to(RAIZ)}")
    print(f"  - {json_path.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
