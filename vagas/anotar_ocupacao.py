"""
Ferramenta para anotar à mão quando cada vaga está ocupada e por qual companhia.
É o gabarito usado para medir o acerto da detecção automática.

Rode a partir da raiz do repositório:

    python -m vagas.anotar_ocupacao --video 30-07 --inicio 00:35:00 --fim 02:35:00

--inicio e --fim são tempos DENTRO do vídeo (não a hora do relógio).
As vagas aparecem já alinhadas a este vídeo (geometria/registro.py).

Teclado
    1 a 8      escolhe a vaga (V1 a V8)
    g l z o    a vaga escolhida fica OCUPADA por GOL / LATAM / aZul / Outra
    v          a vaga escolhida fica VAZIA
    x          apaga a anotação da vaga escolhida feita neste mesmo quadro
    d / a      avança / volta um passo (padrão: 30 s)
    k / j      avança / volta 10 passos
    espaço     liga ou desliga o avanço automático
    s          salva
    h          mostra esta ajuda no terminal
    q ou Esc   salva e sai

Como anotar
- No primeiro quadro, diga o estado de TODAS as vagas (ex.: 1 g, 2 v, 3 l, ...).
- Avance. Quando um avião terminar de estacionar numa vaga, marque a
  companhia nesse quadro. No primeiro quadro em que a vaga estiver vazia
  (o avião já saiu no pushback), marque v.
- Avião só taxiando na frente da vaga não conta.
- A anotação vale do quadro em que foi feita até a próxima mudança.
- Dá para parar e continuar depois: rode o mesmo comando e ele retoma.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # permite rodar também com "python vagas/anotar_ocupacao.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv.video import LeitorVideo, ler_imagem, segundos_para_hms, hms_para_segundos
from geometria.registro import obter_deslocamento
from vagas import regioes
from vagas.definir_regioes import encontrar_video

RAIZ = Path(__file__).resolve().parents[1]
PASTA_ANOTACOES = RAIZ / "anotacoes"
JANELA = "Anotar ocupacao - h para ajuda"

ESTADOS = {
    ord("g"): "gol",
    ord("l"): "latam",
    ord("z"): "azul",
    ord("o"): "outra",
    ord("v"): "vazia",
}

# cores (BGR) e rótulos de cada estado
COR = {
    "vazia": (60, 200, 60),
    "gol": (0, 140, 255),
    "latam": (200, 0, 200),
    "azul": (255, 200, 0),
    "outra": (190, 190, 190),
    "?": (255, 255, 255),
}


class Anotador:

    def __init__(self, leitor, cfg_video, inicio, fim, passo, caminho_json):
        self.leitor = leitor
        self.cfg = cfg_video
        self.vagas = [v["id"] for v in cfg_video["vagas"]]
        self.inicio, self.fim, self.passo = inicio, fim, passo
        self.caminho_json = caminho_json
        self.caminho_csv = caminho_json.with_suffix(".csv")

        self.mudancas = {v: [] for v in self.vagas}   # vaga -> [(t, estado), ...]
        self.t = inicio
        self.max_visto = inicio
        if caminho_json.exists():
            self._carregar()

        self.quadro = leitor.quadro_em(self.t)
        if self.quadro is None:
            raise SystemExit(f"Não foi possível ler o quadro em {segundos_para_hms(self.t)}.")
        self.selecionada = None
        self.auto = False
        self.alterado = False

    # ---------------- dados ----------------

    def _carregar(self):
        dados = json.loads(self.caminho_json.read_text(encoding="utf-8"))
        for vaga, lista in dados["mudancas"].items():
            self.mudancas.setdefault(vaga, [])
            self.mudancas[vaga] = sorted((float(t), e) for t, e in lista)
        self.max_visto = float(dados.get("max_visto", self.inicio))
        self.t = min(max(self.max_visto, self.inicio), self.fim)
        print(f"Retomando a anotação salva em {self.caminho_json.name} "
              f"(parou em {segundos_para_hms(self.t)}).")

    def estado_em(self, vaga, t):
        estado = "?"
        for tm, e in self.mudancas[vaga]:
            if tm <= t + 1e-6:
                estado = e
            else:
                break
        return estado

    def marcar(self, estado):
        if self.selecionada is None:
            print("Escolha a vaga antes (teclas 1 a 8).")
            return
        lista = [(tm, e) for tm, e in self.mudancas[self.selecionada] if abs(tm - self.t) > 1e-6]
        lista.append((self.t, estado))
        self.mudancas[self.selecionada] = sorted(lista)
        self.alterado = True
        print(f"{segundos_para_hms(self.t)}  {self.selecionada} -> {estado}")

    def apagar_marcacao(self):
        if self.selecionada is None:
            return
        antes = len(self.mudancas[self.selecionada])
        self.mudancas[self.selecionada] = [
            (tm, e) for tm, e in self.mudancas[self.selecionada] if abs(tm - self.t) > 1e-6
        ]
        if len(self.mudancas[self.selecionada]) < antes:
            self.alterado = True
            print(f"Apagada a marcação de {self.selecionada} em {segundos_para_hms(self.t)}.")

    def intervalos(self):
        """Converte as mudanças em intervalos [inicio, fim) por vaga (sem os '?')."""
        linhas = []
        for vaga in self.vagas:
            lista = self.mudancas[vaga]
            for i, (t0, estado) in enumerate(lista):
                t1 = lista[i + 1][0] if i + 1 < len(lista) else self.max_visto
                if estado != "?" and t1 > t0:
                    linhas.append((vaga, estado, t0, t1))
        return linhas

    def salvar(self):
        PASTA_ANOTACOES.mkdir(parents=True, exist_ok=True)
        dados = {
            "video": self.leitor.caminho.name,
            "passo_s": self.passo,
            "inicio_s": self.inicio,
            "fim_s": self.fim,
            "max_visto": self.max_visto,
            "mudancas": {v: [[t, e] for t, e in lista] for v, lista in self.mudancas.items()},
        }
        self.caminho_json.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
        with open(self.caminho_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video", "vaga", "estado", "inicio_s", "fim_s", "inicio", "fim"])
            for vaga, estado, t0, t1 in self.intervalos():
                w.writerow([self.leitor.caminho.name, vaga, estado, t0, t1,
                            segundos_para_hms(t0), segundos_para_hms(t1)])
        self.alterado = False
        print(f"Salvo: {self.caminho_json.parent.name}/{self.caminho_json.name} e {self.caminho_csv.name}")

    # ---------------- navegação ----------------

    def ir_para(self, t):
        t = min(max(t, self.inicio), self.fim)
        if abs(t - self.t) < 1e-6:
            return False
        quadro = self.leitor.quadro_em(t)
        if quadro is None:
            return False
        self.t, self.quadro = t, quadro
        self.max_visto = max(self.max_visto, t)
        return True

    # ---------------- desenho ----------------

    def desenhar(self):
        img = self.quadro.copy()
        for vaga in self.cfg["vagas"]:
            estado = self.estado_em(vaga["id"], self.t)
            pts = np.round(np.asarray(vaga["pontos"])).astype(np.int32).reshape(-1, 1, 2)
            espessura = 4 if vaga["id"] == self.selecionada else 2
            cv2.polylines(img, [pts], True, COR[estado], espessura, cv2.LINE_AA)
            x = int(np.asarray(vaga["pontos"])[:, 0].min())
            y = int(np.asarray(vaga["pontos"])[:, 1].min()) - 6
            texto = f"{vaga['id']} {estado.upper()}"
            cv2.putText(img, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR[estado], 1, cv2.LINE_AA)

        progresso = (self.t - self.inicio) / max(self.fim - self.inicio, 1)
        linha1 = (f"tempo {segundos_para_hms(self.t)}  ({progresso:4.0%} de "
                  f"{segundos_para_hms(self.inicio)}-{segundos_para_hms(self.fim)})   "
                  f"passo {self.passo:.0f}s   vaga: {self.selecionada or '-'}"
                  + ("   AUTO" if self.auto else "") + ("   * NAO SALVO" if self.alterado else ""))
        linha2 = ("1-8 vaga | g GOL  l LATAM  z AZUL  o OUTRA  v VAZIA | x apaga | "
                  "a/d 1 passo | j/k 10 passos | espaco auto | s salva | q sai")
        cv2.rectangle(img, (0, 0), (img.shape[1], 46), (0, 0, 0), -1)
        cv2.putText(img, linha1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, linha2, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        return img

    # ---------------- laço principal ----------------

    def rodar(self):
        cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(JANELA, self.quadro.shape[1], self.quadro.shape[0])

        while True:
            cv2.imshow(JANELA, self.desenhar())
            tecla = cv2.waitKey(300 if self.auto else 30) & 0xFF

            if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == 255:
                if self.auto and not self.ir_para(self.t + self.passo):
                    self.auto = False
                continue

            if ord("1") <= tecla <= ord("9"):
                indice = tecla - ord("1")
                if indice < len(self.vagas):
                    self.selecionada = self.vagas[indice]
            elif tecla in ESTADOS:
                self.marcar(ESTADOS[tecla])
            elif tecla == ord("x"):
                self.apagar_marcacao()
            elif tecla in (ord("a"), ord("d"), ord("j"), ord("k")):
                passos = {ord("a"): -1, ord("d"): 1, ord("j"): -10, ord("k"): 10}[tecla]
                self.ir_para(self.t + passos * self.passo)
            elif tecla == 32:
                self.auto = not self.auto
            elif tecla == ord("s"):
                self.salvar()
            elif tecla == ord("h"):
                print(__doc__)
            elif tecla in (ord("q"), 27):
                break

        self.salvar()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Anota a ocupação das vagas ao longo do vídeo.")
    parser.add_argument("--video", required=True, help="caminho ou parte do nome (ex.: 30-07, video1BQ)")
    parser.add_argument("--inicio", default="00:00:00", help="tempo inicial no vídeo (hh:mm:ss)")
    parser.add_argument("--fim", default=None, help="tempo final no vídeo (padrão: inicio + 2 h)")
    parser.add_argument("--passo", type=float, default=30, help="segundos entre quadros (padrão 30)")
    parser.add_argument("--regioes", default=str(regioes.CAMINHO_PADRAO))
    args = parser.parse_args()

    video = encontrar_video(args.video)
    cfg = regioes.carregar(args.regioes)
    quadro_ref = ler_imagem(RAIZ / cfg["referencia"]["imagem"])

    leitor = LeitorVideo(video)
    inicio = hms_para_segundos(args.inicio)
    fim = hms_para_segundos(args.fim) if args.fim else inicio + 7200
    fim = min(fim, max(leitor.duracao - 1, inicio))

    dx, dy, pico = obter_deslocamento(leitor, quadro_ref, cfg)
    print(f"Vídeo: {video.name}")
    print(f"Alinhamento com a referência: dx={dx:.1f} dy={dy:.1f} (confiança {pico:.2f})")
    if pico < 0.1:
        print("Atenção: alinhamento com confiança baixa. Confira se as vagas caem no lugar certo.")
    cfg_video = regioes.deslocar_configuracao(cfg, dx, dy)

    caminho_json = PASTA_ANOTACOES / f"ocupacao_{video.stem}.json"
    print("Aperte h na janela para ver os comandos.")
    try:
        Anotador(leitor, cfg_video, inicio, fim, args.passo, caminho_json).rodar()
    finally:
        leitor.fechar()


if __name__ == "__main__":
    main()
