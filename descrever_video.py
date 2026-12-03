"""
Descreve a ocupação das vagas em um vídeo da câmera 2 de Congonhas.

Para um vídeo novo da mesma câmera (o enquadramento pode ter mudado um pouco):
  1. alinha o vídeo ao quadro de referência (correlação de fase) e leva para
     ele as vagas e as âncoras;
  2. a cada 10 s detecta as caudas, a vaga e a companhia de cada uma (o mesmo
     Observador de vagas/eventos.py, com o teste do overlay que aparece e some);
  3. filtra no tempo e monta as ocupações: vaga, companhia, chegada e saída;
  4. escreve o relatório com horas por vaga e por companhia (vagas/relatorio.py).

Rode na raiz do repositório:

    python descrever_video.py "D:\\gravacoes\\cgh_01-12.mp4"
    python descrever_video.py "D:\\gravacoes\\cgh_01-12.mp4" --inicio 01:00:00 --fim 05:00:00
    python descrever_video.py "D:\\gravacoes\\cgh_01-12.mp4" --hora-inicial 12:24:10
    python descrever_video.py video1BQ --reusar
    python descrever_video.py --todos

O vídeo pode ser um caminho ou um pedaço do nome de um vídeo de data/raw_videos/.
Um vídeo de 12 h leva uns 15 min em CPU (cerca de 0,2 s por amostra).

--reusar        não lê o vídeo: usa as observações já salvas (deste script ou de
                python -m vagas.eventos). Com --inicio/--fim, filtra tudo e só
                depois recorta o trecho, como o vagas.eventos.
--todos         relatório de cada vídeo já processado em experiments/eventos/ e
                um resumo juntando todos (experiments/relatorios/resumo.md).
--hora-inicial  hora do relógio da live no primeiro quadro do vídeo (hh:mm:ss).
                Sem ela, nesta ordem: a leitura do OCR do dataset
                (data/metadata/images_v1.csv), o OCR do relógio nos quadros do
                vídeo (precisa do Tesseract; --sem-ocr desliga) e, por último,
                o tempo do vídeo.

Saídas em experiments/relatorios/<video>/ (ou <video>_<inicio>-<fim>/ para um trecho):
    relatorio.md          o relatório, com as tabelas
    por_vaga.csv          horas ocupada por vaga e companhia, aviões, permanência
    por_companhia.csv     horas-avião paradas, aviões, chegadas e saídas por companhia
    por_hora.csv          média de aviões parados por companhia em cada hora
    ocupacoes.csv         um avião por linha: vaga, companhia, chegada, saída, permanência
    relatorio.png         horas por vaga, por companhia e aviões parados ao longo do tempo
    linha_do_tempo.png    a ocupação de cada vaga ao longo do trecho
    conferencia.jpg       um quadro com as vagas alinhadas e as caudas detectadas
    observacoes.json      o que foi visto em cada amostra (o --reusar lê daqui)
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from cv.video import LeitorVideo, hms_para_segundos, salvar_imagem, segundos_para_hms
from vagas import eventos as ev
from vagas import ocupacao, regioes, relatorio
from vagas.definir_regioes import encontrar_video
from vagas.relogio import hora_inicial_por_ocr

PASTA_SAIDA = RAIZ / "experiments" / "relatorios"
CONFIANCA_MINIMA = 0.1  # pico da correlação de fase; abaixo disso o alinhamento é duvidoso
FONTE_DATASET = "leitura do OCR do dataset (data/metadata/images_v1.csv)"


def _rel(caminho):
    try:
        return str(Path(caminho).resolve().relative_to(RAIZ))
    except ValueError:
        return str(caminho)


def nome_da_pasta(curto, inicio=None, fim=None):
    if inicio is None and fim is None:
        return curto
    a = segundos_para_hms(inicio or 0.0).replace(":", "")
    b = segundos_para_hms(fim).replace(":", "") if fim is not None else "fim"
    return f"{curto}_{a}-{b}"


# ============================================================
# VÍDEO E OBSERVAÇÕES
# ============================================================

def abrir(video):
    """Abre o vídeo e confere o tamanho do quadro (as vagas foram marcadas em 1280x720)."""
    try:
        leitor = LeitorVideo(video)
    except RuntimeError:
        raise SystemExit(f"Não deu para abrir {video}. No Windows, o OpenCV pode falhar com acentos "
                         "no caminho; copie o vídeo para data/raw_videos/ e tente de novo.")
    ref = regioes.carregar()["referencia"]
    if (leitor.largura, leitor.altura) != (ref["largura"], ref["altura"]):
        leitor.fechar()
        raise SystemExit(f"O vídeo tem {leitor.largura}x{leitor.altura}, mas as vagas foram marcadas em "
                         f"{ref['largura']}x{ref['altura']}. Converta antes, por exemplo:\n"
                         f'  ffmpeg -i "{video}" -vf scale={ref["largura"]}:{ref["altura"]} novo_720p.mp4')
    return leitor


def guardar_observacoes(obs, pasta):
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "observacoes.json").write_text(json.dumps(obs, ensure_ascii=False), encoding="utf-8")


def observar(video, inicio, fim, passo, pasta):
    leitor = abrir(video)
    duracao = leitor.duracao
    leitor.fechar()
    a = inicio or 0.0
    b = duracao - 1.0 if fim is None else min(fim, duracao - 1.0)
    if b <= a:
        raise SystemExit(f"Trecho vazio: o vídeo tem {segundos_para_hms(duracao)}.")
    print(f"Processando {video.name} de {segundos_para_hms(a)} a {segundos_para_hms(b)}, um quadro a "
          f"cada {passo:.0f} s (uns {max(1, round((b - a) / passo * 0.22 / 60))} min)")
    obs = ev.observar_video(video, a, b, passo)
    print(f"{len(obs['tempos'])} amostras, {obs['segundos_por_amostra']:.2f} s por amostra.")
    guardar_observacoes(obs, pasta)
    return obs


def observacoes_salvas(texto, curto, pasta):
    """
    Observações já salvas para o --reusar: as deste trecho, as do vídeo inteiro
    feitas por este script ou as de vagas/eventos.py. Devolve (obs, caminho).
    """
    candidatos = [pasta / "observacoes.json", PASTA_SAIDA / curto / "observacoes.json",
                  ev.PASTA_SAIDA / f"observacoes_{curto}.json"]
    candidatos += sorted(ev.PASTA_SAIDA.glob(f"observacoes_*{curto}*.json"))
    candidatos += sorted(PASTA_SAIDA.glob(f"*{curto}*/observacoes.json"))
    for caminho in candidatos:
        if caminho.exists():
            return json.loads(caminho.read_text(encoding="utf-8")), caminho
    raise SystemExit(f"Não há observações salvas de '{texto}'. Rode sem --reusar antes.")


def definir_hora(obs, video, hora_inicial, usar_ocr):
    """Devolve (hora0, fonte): hora do relógio no tempo 0 do vídeo (ou None) e de onde ela veio."""
    if hora_inicial:
        return hms_para_segundos(hora_inicial) % 86400, "informada com --hora-inicial"
    if obs.get("hora0") is not None:
        return obs["hora0"], obs.get("fonte_hora", FONTE_DATASET)
    sem = "os horários são o tempo do vídeo; use --hora-inicial para corrigir"
    if not usar_ocr or video is None:
        return None, f"sem relógio: {sem}"
    print("Lendo o relógio da live por OCR...")
    leitor = LeitorVideo(video)
    try:
        hora0, explicacao = hora_inicial_por_ocr(leitor, obs["tempos"][0], obs["tempos"][-1])
    finally:
        leitor.fechar()
    if hora0 is None:
        return None, f"sem relógio ({explicacao}): {sem}"
    return hora0, explicacao


def informacoes(obs, fonte_hora):
    dx, dy, pico = (list(obs.get("deslocamento") or [0.0, 0.0, 0.0]) + [0.0, 0.0, 0.0])[:3]
    info = {"deslocamento": [dx, dy, pico], "fonte_hora": fonte_hora}
    if obs.get("deslocamento") and pico < CONFIANCA_MINIMA:
        info["aviso"] = ("Alinhamento duvidoso: confira conferencia.jpg; se as vagas estiverem fora do "
                         "lugar, os números não valem")
    return info


# ============================================================
# RELATÓRIO
# ============================================================

def gerar(obs, pasta, info, inicio=None, fim=None):
    """Filtra tudo o que foi observado, recorta o trecho pedido e grava o relatório."""
    p = ev.carregar_parametros()
    todas, estados_todos = ev.extrair_eventos(obs, p)
    trecho, ocupacoes, estados = ev.recortar_trecho(obs, todas, estados_todos, inicio, fim)
    r = relatorio.calcular(trecho, ocupacoes, estados)
    relatorio.salvar(r, trecho, ocupacoes, estados, pasta, {**info, "parametros": p})
    return r, trecho


def imagem_de_conferencia(video, trecho, caminho):
    """
    Um quadro do trecho com as vagas já alinhadas e as caudas detectadas, para
    conferir se as vagas caíram no lugar. Escolhe uma amostra sem overlay
    escondendo vaga, perto das 14 h do relógio quando há relógio (de dia).
    """
    tempos, hora0 = trecho["tempos"], trecho.get("hora0")
    livres = [t for i, t in enumerate(tempos)
              if all(lista[i] != ev.ENCOBERTA for lista in trecho["vistos"].values())] or tempos
    if hora0 is not None:
        t = min(livres, key=lambda s: abs((s + hora0) % 86400 - 14 * 3600))
    else:
        t = livres[len(livres) // 2]
    leitor = LeitorVideo(video)
    try:
        observador = ev.Observador(leitor)
        quadro = leitor.quadro_em(t)
        caudas = observador.observar(quadro) if quadro is not None else []
        ocultas = observador.encobertas(quadro) if quadro is not None else set()
    finally:
        leitor.fechar()
    if quadro is None:
        return None
    img = ocupacao.desenhar_deteccoes(quadro, observador.cfg, caudas)
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    for c in caudas:
        if c["vaga"]:
            x0, _, _, y1 = [int(round(v)) for v in c["caixa"]]
            cv2.putText(img, c["companhia"].upper(), (x0, y1 + 16), fonte, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, c["companhia"].upper(), (x0, y1 + 16), fonte, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    texto = (f"{ev.relogio(t, hora0)}   alinhamento dx={observador.dx:+.1f} dy={observador.dy:+.1f} "
             f"(confianca {observador.pico:.2f})")
    if ocultas:
        texto += "   encoberta: " + ", ".join(sorted(ocultas))
    faixa = img.copy()
    cv2.rectangle(faixa, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
    img = cv2.addWeighted(faixa, 0.65, img, 0.35, 0)
    cv2.putText(img, texto, (14, 29), fonte, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    salvar_imagem(caminho, img)
    return caminho


def mostrar(r, info, pasta):
    """Resumo no terminal."""
    usadas = relatorio.companhias_usadas(r)
    nomes = [relatorio.NOME[c] for c in usadas]
    print(f"\nHora do relógio: {info['fonte_hora']}")
    dx, dy, pico = info["deslocamento"]
    print(f"Alinhamento: dx={dx:+.1f} dy={dy:+.1f} (confiança {pico:.2f})")
    if info.get("aviso"):
        print(f"ATENÇÃO: {info['aviso']}.")
    print(f"\n{r['chegadas']} chegadas, {r['saidas']} saídas e {r['avioes']} aviões em "
          f"{r['horas_observadas']:.1f} h analisadas.")
    print("\nHoras ocupadas por vaga (* = vaga do fundo, menos confiável):")
    print("  vaga    total  %tempo " + "".join(f"{n:>8s}" for n in nomes) + "  aviões")
    for l in r["vagas"]:
        nome = l["vaga"] + ("" if l["confiavel"] else "*")
        print(f"  {nome:5s} {l['horas_ocupada']:7.1f} {l['fracao_ocupada'] * 100:6.0f}% "
              + "".join(f"{l[f'horas_{relatorio.chave(c)}']:8.1f}" for c in usadas) + f"  {l['avioes']:6d}")
    print("\nHoras-avião paradas por companhia:")
    print("  companhia      total  só V1-V5  aviões  chegadas  saídas")
    for l in r["companhias"]:
        print(f"  {relatorio.NOME[l['companhia']]:13s} {l['horas_aviao']:6.1f} {l['horas_aviao_v1_v5']:9.1f} "
              f"{l['avioes']:7d} {l['chegadas']:9d} {l['saidas']:7d}")
    print(f"\nRelatório em {_rel(pasta / 'relatorio.md')} (com os CSVs e as figuras na mesma pasta).")


# ============================================================
# TODOS OS VÍDEOS JÁ PROCESSADOS
# ============================================================

def _ordem(caminho):
    """Por data (dd-mm-aa no nome); os sem data no fim."""
    partes = caminho.stem.replace("observacoes_", "").split("-")
    if len(partes) == 3 and all(x.isdigit() for x in partes):
        return (0, partes[2], partes[1], partes[0])
    return (1, caminho.stem, "", "")


def resumo_md(linhas_cia, linhas_vaga):
    num = relatorio._num
    videos = list(dict.fromkeys(l["video"] for l in linhas_cia))
    cias = [c for c in relatorio.CIAS if any(l["companhia"] == c and l["horas_aviao"] > 0 for l in linhas_cia)]
    L = ["# Ocupação prevista nos vídeos processados", "",
         "Gerado por `python descrever_video.py --todos`. Cada vídeo tem o relatório completo na sua pasta.", "",
         "## Horas-avião paradas por companhia", "",
         "Todas as vagas; entre parênteses, só V1–V5, as vagas mais confiáveis.", "",
         "| Vídeo | Trecho | " + " | ".join(relatorio.NOME[c] for c in cias) + " | Total |",
         "|---|---|" + "---|" * (len(cias) + 1)]
    for v in videos:
        ls = {l["companhia"]: l for l in linhas_cia if l["video"] == v}
        um = next(iter(ls.values()))
        cel = [f"{num(ls[c]['horas_aviao'])} ({num(ls[c]['horas_aviao_v1_v5'])})" if c in ls else "0"
               for c in cias]
        tot = sum(l["horas_aviao"] for l in ls.values())
        tot15 = sum(l["horas_aviao_v1_v5"] for l in ls.values())
        L.append(f"| [{v}]({v}/relatorio.md) | {um['de']} a {um['ate']} ({num(um['horas_observadas'])} h) | "
                 + " | ".join(cel) + f" | {num(tot)} ({num(tot15)}) |")
    ids = list(dict.fromkeys(l["vaga"] for l in linhas_vaga))
    L += ["", "## Fração do tempo em que cada vaga ficou ocupada", "",
          "| Vídeo | " + " | ".join(i if i in relatorio.VAGAS_CONFIAVEIS else f"{i}*" for i in ids) + " |",
          "|---|" + "---|" * len(ids)]
    for v in videos:
        ls = {l["vaga"]: l for l in linhas_vaga if l["video"] == v}
        L.append(f"| {v} | " + " | ".join(relatorio._pct(ls[i]["fracao_ocupada"]) if i in ls else "" for i in ids)
                 + " |")
    L += ["", "\\* vagas do fundo, menos confiáveis (acurácia de 0,50 a 0,85 no teste).",
          "Os vídeos incluem a noite, quando a detecção piora e não há gabarito.", ""]
    return "\n".join(L)


def todos():
    caminhos = sorted(ev.PASTA_SAIDA.glob("observacoes_*.json"), key=_ordem)
    if not caminhos:
        raise SystemExit("Nenhuma observação salva em experiments/eventos/.")
    linhas_cia, linhas_vaga = [], []
    for caminho in caminhos:
        obs = json.loads(caminho.read_text(encoding="utf-8"))
        curto = ev.nome_curto(obs["video"])
        pasta = PASTA_SAIDA / curto
        fonte = FONTE_DATASET if obs.get("hora0") is not None else "sem relógio: os horários são o tempo do vídeo"
        info = informacoes(obs, fonte)
        r, trecho = gerar(obs, pasta, info)
        try:
            imagem_de_conferencia(encontrar_video(obs["video"]), trecho, pasta / "conferencia.jpg")
        except SystemExit:
            pass  # sem o vídeo em data/raw_videos/: fica sem a imagem de conferência
        hora0 = trecho.get("hora0")
        de = ev.relogio(trecho["tempos"][0], hora0)[:5]
        ate = ev.relogio(trecho["tempos"][-1] + trecho["passo"], hora0)[:5]
        for l in r["companhias"]:
            linhas_cia.append({"video": curto, "de": de, "ate": ate, "horas_observadas": r["horas_observadas"], **l})
        for l in r["vagas"]:
            linhas_vaga.append({"video": curto, **l})
        total = sum(l["horas_aviao"] for l in r["companhias"])
        print(f"  {curto:10s} {de} a {ate}: {r['chegadas']} chegadas, {total:.1f} horas-avião -> {_rel(pasta)}")
    relatorio.salvar_csv(PASTA_SAIDA / "resumo_companhias.csv", linhas_cia)
    relatorio.salvar_csv(PASTA_SAIDA / "resumo_vagas.csv", linhas_vaga)
    (PASTA_SAIDA / "resumo.md").write_text(resumo_md(linhas_cia, linhas_vaga), encoding="utf-8")
    print(f"Resumo em {_rel(PASTA_SAIDA / 'resumo.md')}, resumo_companhias.csv e resumo_vagas.csv.")


# ============================================================
# LINHA DE COMANDO
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Relatório de ocupação das vagas de um vídeo da câmera 2.")
    parser.add_argument("video", nargs="?", help="caminho do vídeo ou parte do nome (ex.: video1BQ)")
    parser.add_argument("--inicio", help="tempo inicial no vídeo (hh:mm:ss); padrão: o começo")
    parser.add_argument("--fim", help="tempo final no vídeo (hh:mm:ss); padrão: o fim")
    parser.add_argument("--passo", type=float, help="segundos entre amostras (padrão 10)")
    parser.add_argument("--hora-inicial", help="hora do relógio da live no primeiro quadro do vídeo (hh:mm:ss)")
    parser.add_argument("--reusar", action="store_true", help="usa observações já salvas (não lê o vídeo)")
    parser.add_argument("--sem-ocr", action="store_true", help="não tenta ler o relógio da live por OCR")
    parser.add_argument("--todos", action="store_true", help="relatório de todos os vídeos já processados")
    parser.add_argument("--saida", help="pasta de saída (padrão: experiments/relatorios/<video>)")
    args = parser.parse_args()

    if args.todos:
        todos()
        return
    if not args.video:
        parser.error("informe o vídeo (ou use --todos)")

    inicio = hms_para_segundos(args.inicio) if args.inicio else None
    fim = hms_para_segundos(args.fim) if args.fim else None
    try:
        video = encontrar_video(args.video)
    except SystemExit:
        if not args.reusar:
            raise
        video = None  # --reusar funciona sem o vídeo, só não gera a imagem de conferência
    curto = ev.nome_curto(video.name) if video else args.video
    pasta = Path(args.saida) if args.saida else PASTA_SAIDA / nome_da_pasta(curto, inicio, fim)

    if args.reusar:
        obs, caminho = observacoes_salvas(args.video, curto, pasta)
        print(f"Observações de {_rel(caminho)}: {len(obs['tempos'])} amostras "
              f"({segundos_para_hms(obs['tempos'][0])} a {segundos_para_hms(obs['tempos'][-1])})")
        corte = (inicio, fim)
    else:
        caminho = pasta / "observacoes.json"
        obs = observar(video, inicio, fim, args.passo or ev.carregar_parametros()["passo"], pasta)
        corte = (None, None)

    hora0, fonte = definir_hora(obs, video, args.hora_inicial, not args.sem_ocr)
    if hora0 != obs.get("hora0") or fonte != obs.get("fonte_hora", FONTE_DATASET):
        obs["hora0"], obs["fonte_hora"] = hora0, fonte
        if caminho.resolve().parent != ev.PASTA_SAIDA.resolve():  # não mexe nas saídas do vagas.eventos
            guardar_observacoes(obs, caminho.parent)
    info = informacoes(obs, fonte)
    r, trecho = gerar(obs, pasta, info, *corte)
    if video is not None:
        imagem_de_conferencia(video, trecho, pasta / "conferencia.jpg")
    mostrar(r, info, pasta)


if __name__ == "__main__":
    main()
