"""
Relatório da ocupação prevista: horas por vaga e por companhia.

Parte das ocupações e dos estados já filtrados por vagas/eventos.py
(extrair_eventos) e resume o trecho analisado:

  por vaga:       horas ocupada, no total e por companhia; fração do tempo;
                  aviões, chegadas e saídas; permanência média e a maior;
                  horas em que um overlay escondia a vaga.
  por companhia:  horas-avião paradas (soma das vagas, e só V1-V5), aviões,
                  chegadas, saídas, permanência média, média e máximo de
                  aviões parados ao mesmo tempo.
  por hora:       média de aviões parados de cada companhia em cada hora.

As horas vêm dos estados filtrados: cada amostra ocupada vale `passo`
segundos (10 s). Horas-avião somam as vagas: 2 aviões parados por 1 h são
2 horas-avião. A permanência só entra na média quando a chegada e a saída
caem dentro do trecho; um avião que já estava na vaga no início, ou que
continua lá no fim, conta nas horas, mas não na média da permanência.

As vagas do fundo (V6-V8) erram bem mais que as outras (acurácia de 0,50 a
0,85 no teste, contra 0,98 a 0,99 em V1-V5). Por isso as horas por companhia
também saem só com V1-V5.

Quem usa é o descrever_video.py, na raiz do repositório:

    r = relatorio.calcular(obs, ocupacoes, estados)
    relatorio.salvar(r, obs, ocupacoes, estados, pasta, info)
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from cv.video import segundos_para_hms
from vagas import eventos as ev

VAGAS_CONFIAVEIS = ["V1", "V2", "V3", "V4", "V5"]
CIAS = ev.COMPANHIAS + ["?"]  # "?" = ocupação em que nenhuma cauda foi classificada
NOME = {"gol": "GOL", "latam": "LATAM", "azul": "AZUL", "outra": "Outra", "?": "Sem companhia"}


def chave(c):
    """Nome da coluna de uma companhia nos CSVs."""
    return "sem_companhia" if c == "?" else c


# ============================================================
# CÁLCULO
# ============================================================

def permanencias(ocupacoes):
    """Minutos de cada ocupação cuja chegada e saída caem dentro do trecho."""
    return [(o["saida_s"] - o["chegada_s"]) / 60.0 for o in ocupacoes
            if o["chegada_s"] is not None and o["saida_s"] is not None]


def avioes_por_amostra(obs, estados, vagas=None):
    """{companhia: vetor com quantos aviões dela estão parados em cada amostra}."""
    ids = [v for v in obs["ids"] if vagas is None or v in vagas]
    n = len(obs["tempos"])
    cont = {c: np.zeros(n, dtype=np.int32) for c in CIAS}
    for v in ids:
        for i, c in enumerate(estados[v]):
            if c:
                cont[c if c in cont else "?"][i] += 1
    return cont


def por_vaga(obs, ocupacoes, estados):
    passo, n = obs["passo"], len(obs["tempos"])
    linhas = []
    for v in obs["ids"]:
        cont = Counter(c if c in CIAS else "?" for c in estados[v] if c)
        oc = [o for o in ocupacoes if o["vaga"] == v]
        perm = permanencias(oc)
        ocupada = sum(cont.values())
        linhas.append({
            "vaga": v,
            "horas_ocupada": ocupada * passo / 3600.0,
            "fracao_ocupada": ocupada / n if n else 0.0,
            **{f"horas_{chave(c)}": cont.get(c, 0) * passo / 3600.0 for c in CIAS},
            "avioes": len(oc),
            "chegadas": sum(o["chegada_s"] is not None for o in oc),
            "saidas": sum(o["saida_s"] is not None for o in oc),
            "permanencia_media_min": float(np.mean(perm)) if perm else None,
            "permanencia_max_min": float(max(perm)) if perm else None,
            "horas_encoberta": sum(c == ev.ENCOBERTA for c in obs["vistos"][v]) * passo / 3600.0,
            "confiavel": v in VAGAS_CONFIAVEIS,
        })
    return linhas


def por_companhia(obs, ocupacoes, estados):
    passo, n = obs["passo"], len(obs["tempos"])
    todas = avioes_por_amostra(obs, estados)
    confiaveis = avioes_por_amostra(obs, estados, VAGAS_CONFIAVEIS)
    linhas = []
    for c in CIAS:
        oc = [o for o in ocupacoes if o["companhia"] == c]
        if c == "?" and not oc and not todas[c].any():
            continue
        perm = permanencias(oc)
        linhas.append({
            "companhia": c,
            "horas_aviao": float(todas[c].sum()) * passo / 3600.0,
            "horas_aviao_v1_v5": float(confiaveis[c].sum()) * passo / 3600.0,
            "avioes": len(oc),
            "chegadas": sum(o["chegada_s"] is not None for o in oc),
            "saidas": sum(o["saida_s"] is not None for o in oc),
            "permanencia_media_min": float(np.mean(perm)) if perm else None,
            "media_ao_mesmo_tempo": float(todas[c].mean()) if n else 0.0,
            "maximo_ao_mesmo_tempo": int(todas[c].max()) if n else 0,
        })
    return linhas


def por_hora(obs, estados):
    """Média de aviões parados por companhia em cada hora cheia do relógio (ou do vídeo)."""
    tempos = np.asarray(obs["tempos"], dtype=float)
    if len(tempos) == 0:
        return []
    # sem o módulo de 24 h: depois da meia-noite vêm as horas 24, 25..., e a ordem fica certa
    hora = np.floor((tempos + (obs.get("hora0") or 0.0)) / 3600.0).astype(int)
    cont = avioes_por_amostra(obs, estados)
    linhas = []
    for h in np.unique(hora):
        sel = hora == h
        linha = {"hora": f"{h % 24:02d}:00", "minutos": float(sel.sum()) * obs["passo"] / 60.0}
        for c in CIAS:
            linha[chave(c)] = float(cont[c][sel].mean())
        linha["total"] = sum(linha[chave(c)] for c in CIAS)
        linhas.append(linha)
    return linhas


def calcular(obs, ocupacoes, estados):
    """Tudo o que vai no relatório, a partir do trecho já filtrado."""
    n = len(obs["tempos"])
    eventos = ev.lista_de_eventos(ocupacoes)
    total = sum(avioes_por_amostra(obs, estados).values()) if n else np.zeros(0)
    return {
        "vagas": por_vaga(obs, ocupacoes, estados),
        "companhias": por_companhia(obs, ocupacoes, estados),
        "horas": por_hora(obs, estados),
        "horas_observadas": n * obs["passo"] / 3600.0,
        "amostras": n,
        "chegadas": sum(e["tipo"] == "chegada" for e in eventos),
        "saidas": sum(e["tipo"] == "saida" for e in eventos),
        "avioes": len(ocupacoes),
        "media_ao_mesmo_tempo": float(total.mean()) if n else 0.0,
        "maximo_ao_mesmo_tempo": int(total.max()) if n else 0,
    }


# ============================================================
# TEXTO
# ============================================================

def _num(x, casas=1):
    return f"{x:.{casas}f}".replace(".", ",")


def _pct(fracao):
    return f"{fracao * 100:.0f}%"


def _minutos(m):
    if m is None:
        return "—"
    m = int(round(m))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def _hora(t, hora0):
    return ev.relogio(t, hora0)[:5]


def linhas_ocupacoes(obs, ocupacoes):
    """Uma linha por avião, com a permanência (mínima, se a chegada ou a saída ficou fora do trecho)."""
    hora0 = obs.get("hora0")
    linhas = []
    for o in ocupacoes:
        completa = o["chegada_s"] is not None and o["saida_s"] is not None
        minutos = ((o["saida_s"] - o["chegada_s"]) if completa else (o["fim_s"] - o["inicio_s"])) / 60.0
        linhas.append({
            "vaga": o["vaga"], "companhia": o["companhia"],
            "chegada_relogio": _hora(o["chegada_s"], hora0) if o["chegada_s"] is not None else "antes do início",
            "saida_relogio": _hora(o["saida_s"], hora0) if o["saida_s"] is not None else "depois do fim",
            "chegada_video": segundos_para_hms(o["chegada_s"]) if o["chegada_s"] is not None else "",
            "saida_video": segundos_para_hms(o["saida_s"]) if o["saida_s"] is not None else "",
            "permanencia_min": minutos, "permanencia_completa": completa,
            "votos": " ".join(f"{k}:{v}" for k, v in sorted(o.get("votos", {}).items())),
        })
    return linhas


def companhias_usadas(r):
    return [c for c in CIAS if any(l[f"horas_{chave(c)}"] > 0 for l in r["vagas"])
            or any(l["companhia"] == c and l["avioes"] for l in r["companhias"])]


def markdown(r, obs, ocupacoes, info):
    """O relatório em Markdown (o relatorio.md da pasta de saída)."""
    hora0 = obs.get("hora0")
    passo = obs["passo"]
    t_ini, t_fim = obs["tempos"][0], obs["tempos"][-1] + passo
    usadas = companhias_usadas(r)
    p = info.get("parametros", {})
    dx, dy, pico = (list(info.get("deslocamento") or [0.0, 0.0, 0.0]) + [0.0, 0.0, 0.0])[:3]
    relogio_ou_video = "do relógio da live" if hora0 is not None else "do vídeo (sem relógio)"

    L = [f"# Ocupação das vagas: {ev.nome_curto(obs['video'])}", ""]
    L.append(f"- Vídeo: `{obs['video']}`")
    amostras = f"{r['amostras']:,}".replace(",", ".")
    L.append(f"- Trecho: {_hora(t_ini, hora0)} a {_hora(t_fim, hora0)} {relogio_ou_video}, "
             f"{_num(r['horas_observadas'])} h, {amostras} amostras, uma a cada {passo:.0f} s")
    L.append(f"- Hora do relógio: {info.get('fonte_hora', 'desconhecida')}")
    L.append(f"- Alinhamento com a referência: dx = {_num(dx)} px, dy = {_num(dy)} px "
             f"(confiança {_num(pico, 2)})" + (f". **{info['aviso']}**" if info.get("aviso") else ""))
    if p:
        L.append(f"- Filtros: mediana de {p['janela_mediana']:.0f} s; chegada confirmada após "
                 f"{p['confirmar_chegada']:.0f} s ocupada, saída após {p['confirmar_saida']:.0f} s vazia")
    L.append("")

    L += ["## Resumo", ""]
    total_aviao = sum(l["horas_aviao"] for l in r["companhias"])
    texto = (f"{r['chegadas']} chegadas e {r['saidas']} saídas; {r['avioes']} aviões ocuparam as vagas "
             f"(contando os que já estavam lá no início e os que continuavam no fim). "
             f"Em média havia {_num(r['media_ao_mesmo_tempo'])} aviões parados ao mesmo tempo, "
             f"no máximo {r['maximo_ao_mesmo_tempo']}.")
    if total_aviao > 0:
        top = max(r["companhias"], key=lambda l: l["horas_aviao"])
        vaga = max(r["vagas"], key=lambda l: l["fracao_ocupada"])
        texto += (f" A {NOME[top['companhia']]} somou mais horas paradas: {_num(top['horas_aviao'])} de "
                  f"{_num(total_aviao)} horas-avião ({_pct(top['horas_aviao'] / total_aviao)}). "
                  f"A vaga mais ocupada foi a {vaga['vaga']} ({_pct(vaga['fracao_ocupada'])} do tempo).")
    L += [texto, ""]

    L += ["## Por vaga", ""]
    L.append("| Vaga | Ocupada | % do tempo | " + " | ".join(NOME[c] for c in usadas)
             + " | Aviões | Permanência média | Maior permanência | Encoberta |")
    L.append("|---|" + "---|" * (len(usadas) + 6))
    for l in r["vagas"]:
        nome = l["vaga"] if l["confiavel"] else f"{l['vaga']}*"
        L.append(f"| {nome} | {_num(l['horas_ocupada'])} h | {_pct(l['fracao_ocupada'])} | "
                 + " | ".join(f"{_num(l[f'horas_{chave(c)}'])} h" for c in usadas)
                 + f" | {l['avioes']} | {_minutos(l['permanencia_media_min'])} | "
                 f"{_minutos(l['permanencia_max_min'])} | {_num(l['horas_encoberta'])} h |")
    L += ["", "\\* vaga do fundo, menos confiável (ver as notas no fim).", ""]

    L += ["## Por companhia", ""]
    L.append("| Companhia | Horas-avião paradas | Só V1–V5 | Aviões | Chegadas | Saídas | "
             "Permanência média | Média ao mesmo tempo | Máximo ao mesmo tempo |")
    L.append("|---|" + "---|" * 8)
    for l in r["companhias"]:
        L.append(f"| {NOME[l['companhia']]} | {_num(l['horas_aviao'])} h | {_num(l['horas_aviao_v1_v5'])} h | "
                 f"{l['avioes']} | {l['chegadas']} | {l['saidas']} | {_minutos(l['permanencia_media_min'])} | "
                 f"{_num(l['media_ao_mesmo_tempo'])} | {l['maximo_ao_mesmo_tempo']} |")
    L.append("")

    L += ["## Aviões parados em cada hora (média)", ""]
    L.append("| Hora | " + " | ".join(NOME[c] for c in usadas) + " | Total |")
    L.append("|---|" + "---|" * (len(usadas) + 1))
    for l in r["horas"]:
        parcial = f" ({l['minutos']:.0f} min)" if l["minutos"] < 59.5 else ""
        L.append(f"| {l['hora']}{parcial} | " + " | ".join(_num(l[chave(c)]) for c in usadas)
                 + f" | {_num(l['total'])} |")
    L.append("")

    L += ["## Aviões, um por linha", ""]
    L.append("| Vaga | Companhia | Chegada | Saída | Permanência |")
    L.append("|---|---|---|---|---|")
    for l in linhas_ocupacoes(obs, ocupacoes):
        perm = _minutos(l["permanencia_min"])
        L.append(f"| {l['vaga']} | {NOME.get(l['companhia'], l['companhia'])} | {l['chegada_relogio']} | "
                 f"{l['saida_relogio']} | {perm if l['permanencia_completa'] else 'pelo menos ' + perm} |")
    L.append("")

    L += ["## Como ler", ""]
    L.append(f"- As horas vêm do estado filtrado de cada vaga: cada amostra ocupada vale {passo:.0f} s. "
             "Horas-avião somam as vagas (2 aviões parados por 1 h = 2 horas-avião).")
    L.append("- A permanência média só usa os aviões que chegaram e saíram dentro do trecho.")
    L.append("- V6–V8 são as vagas do fundo: no teste, a acurácia delas foi de 0,50 a 0,85, contra 0,98 a 0,99 "
             "em V1–V5. A coluna \"Só V1–V5\" é a mais confiável.")
    L.append("- À noite a detecção piora e não há gabarito para medir o erro; leia as horas da noite com cuidado.")
    L.append("- \"Encoberta\" é o tempo em que um overlay da live (o banner sobre a V1) escondia a vaga; "
             "nesse tempo a vaga mantém o estado anterior.")
    L.append("")
    return "\n".join(L)


# ============================================================
# ARQUIVOS
# ============================================================

def salvar_csv(caminho, linhas):
    if not linhas:
        return
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        for l in linhas:
            w.writerow({k: ("" if v is None else round(v, 4) if isinstance(v, float) else v)
                        for k, v in l.items()})


def figura(r, obs, estados, caminho):
    """Horas ocupadas por vaga, horas-avião por companhia e aviões parados ao longo do tempo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    tinta, quieto, grade = "#191919", "#666666", "#ececec"
    hora0 = obs.get("hora0")
    passo = obs["passo"]
    t_ini, t_fim = obs["tempos"][0], obs["tempos"][-1] + passo
    usadas = companhias_usadas(r)
    total_h = r["horas_observadas"]

    fig = plt.figure(figsize=(13, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], width_ratios=[1.3, 1.0], hspace=0.42, wspace=0.3)
    ax_v, ax_c, ax_t = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    def limpar(ax):
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(axis="x", colors=quieto, labelsize=8.5)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.grid(axis="x", color=grade, linewidth=0.8)
        ax.set_axisbelow(True)

    # 1. horas ocupadas em cada vaga, por companhia; a linha tracejada é a duração do trecho
    vagas = r["vagas"]
    for k, l in enumerate(vagas):
        x = 0.0
        for c in usadas:
            h = l[f"horas_{chave(c)}"]
            if h > 0:
                ax_v.barh(k, h, left=x, height=0.62, color=ev.CORES[c], edgecolor="white", linewidth=1.5,
                          alpha=1.0 if l["confiavel"] else 0.45)
                x += h
        ax_v.text(x + total_h * 0.015, k, f"{_num(l['horas_ocupada'])} h · {_pct(l['fracao_ocupada'])}",
                  va="center", fontsize=8.5, color=tinta,
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax_v.axvline(total_h, color="#9a9a9a", linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    ax_v.text(total_h, -0.75, f"duração do trecho: {_num(total_h)} h", ha="right", va="bottom",
              fontsize=8, color=quieto)
    ax_v.set_yticks(range(len(vagas)))
    ax_v.set_yticklabels([l["vaga"] for l in vagas])
    for rotulo, l in zip(ax_v.get_yticklabels(), vagas):
        rotulo.set_color(tinta if l["confiavel"] else quieto)
    ax_v.set_ylim(len(vagas) - 0.5, -1.0)
    ax_v.set_xlim(0, total_h * 1.25 if total_h > 0 else 1)
    ax_v.set_xlabel("horas ocupada (mais claro: vagas do fundo, menos confiáveis)", fontsize=8.5, color=quieto)
    ax_v.set_title("Horas ocupadas em cada vaga", loc="left", fontsize=10.5, color=tinta)
    limpar(ax_v)

    # 2. horas-avião por companhia: escuro = V1-V5, claro = V6-V8
    cias = [l for l in r["companhias"] if l["horas_aviao"] > 0]
    maior = max([l["horas_aviao"] for l in cias] + [1e-9])
    for k, l in enumerate(cias):
        c = l["companhia"]
        a, b = l["horas_aviao_v1_v5"], l["horas_aviao"] - l["horas_aviao_v1_v5"]
        ax_c.barh(k, a, height=0.62, color=ev.CORES[c], edgecolor="white", linewidth=1.5)
        if b > 0:
            ax_c.barh(k, b, left=a, height=0.62, color=ev.CORES[c], alpha=0.45, edgecolor="white", linewidth=1.5)
        ax_c.text(l["horas_aviao"] + maior * 0.02, k,
                  f"{_num(l['horas_aviao'])} h ({_num(a)} em V1–V5)", va="center", fontsize=8.5, color=tinta)
    ax_c.set_yticks(range(len(cias)))
    ax_c.set_yticklabels([NOME[l["companhia"]] for l in cias])
    ax_c.set_ylim(len(cias) - 0.5, -0.6)
    ax_c.set_xlim(0, maior * 1.55)
    ax_c.set_xlabel("horas-avião paradas (escuro: V1–V5; claro: V6–V8)", fontsize=8.5, color=quieto)
    ax_c.set_title("Horas-avião paradas por companhia", loc="left", fontsize=10.5, color=tinta)
    limpar(ax_c)

    # 3. quantos aviões de cada companhia estavam parados em cada amostra
    cont = avioes_por_amostra(obs, estados)
    x = (np.asarray(obs["tempos"], dtype=float) + (hora0 or 0.0)) / 3600.0
    x = np.append(x, x[-1] + passo / 3600.0)
    base = np.zeros(len(x))
    for c in usadas:
        y = np.append(cont[c], cont[c][-1]).astype(float)
        if y.any():
            ax_t.fill_between(x, base, base + y, step="post", color=ev.CORES[c], linewidth=0)
            base = base + y
    ax_t.set_xlim(x[0], x[-1])
    ax_t.set_ylim(0, len(obs["ids"]))
    ax_t.yaxis.set_major_locator(MultipleLocator(2))
    duracao = x[-1] - x[0]
    ax_t.xaxis.set_major_locator(MultipleLocator(0.25 if duracao <= 2 else 0.5 if duracao <= 5 else 1.0))
    ax_t.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{int(v) % 24:02d}:{int(round((v % 1) * 60)) % 60:02d}"))
    ax_t.set_xlabel("hora do relógio da live" if hora0 is not None else "tempo do vídeo",
                    fontsize=8.5, color=quieto)
    ax_t.set_ylabel("aviões parados", fontsize=8.5, color=quieto)
    ax_t.set_title("Aviões parados ao longo do tempo, por companhia (todas as vagas)",
                   loc="left", fontsize=10.5, color=tinta)
    limpar(ax_t)
    ax_t.grid(axis="y", color=grade, linewidth=0.8)
    ax_t.tick_params(axis="y", colors=quieto, labelsize=8.5)

    fig.legend(handles=[Patch(facecolor=ev.CORES[c], label=NOME[c]) for c in usadas],
               loc="upper left", bbox_to_anchor=(0.06, 0.935), ncol=len(usadas), frameon=False, fontsize=9)
    total_aviao = sum(l["horas_aviao"] for l in r["companhias"])
    subtitulo = f"{r['chegadas']} chegadas e {r['saidas']} saídas"
    if total_aviao > 0:
        top = max(r["companhias"], key=lambda l: l["horas_aviao"])
        subtitulo += (f"; {NOME[top['companhia']]} com mais horas paradas "
                      f"({_num(top['horas_aviao'])} de {_num(total_aviao)} horas-avião)")
    fig.text(0.06, 0.985, f"Ocupação prevista, {ev.nome_curto(obs['video'])}: "
             f"{_hora(t_ini, hora0)} a {_hora(t_fim, hora0)}", fontsize=13, color=tinta, va="top")
    fig.text(0.06, 0.955, subtitulo, fontsize=9.5, color=quieto, va="top")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.07)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=120)
    plt.close(fig)
    return caminho


def salvar(r, obs, ocupacoes, estados, pasta, info):
    """Grava relatorio.md, os CSVs e as figuras na pasta. Devolve a lista de arquivos."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    salvar_csv(pasta / "por_vaga.csv", r["vagas"])
    salvar_csv(pasta / "por_companhia.csv", r["companhias"])
    salvar_csv(pasta / "por_hora.csv", r["horas"])
    salvar_csv(pasta / "ocupacoes.csv", linhas_ocupacoes(obs, ocupacoes))
    (pasta / "relatorio.md").write_text(markdown(r, obs, ocupacoes, info), encoding="utf-8")
    figura(r, obs, estados, pasta / "relatorio.png")
    ev.figura(obs, ocupacoes, pasta / "linha_do_tempo.png")
    return [pasta / n for n in ("relatorio.md", "por_vaga.csv", "por_companhia.csv", "por_hora.csv",
                                "ocupacoes.csv", "relatorio.png", "linha_do_tempo.png")]
