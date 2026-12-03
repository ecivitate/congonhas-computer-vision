"""
Ferramenta para marcar as regiões sobre um quadro da câmera.

Rode a partir da raiz do repositório (pasta congonhas-computer-vision):

    python -m vagas.definir_regioes --video 30-07 --tempo 01:00:00

--video aceita o caminho do vídeo ou só um pedaço do nome de um arquivo em
data/raw_videos (por exemplo 30-07, 14-08, video1BQ).

Mouse
    clique esquerdo   adiciona um ponto ao polígono atual
    clique direito    fecha o polígono (precisa de 3 pontos ou mais)

Teclado
    1 / 2 / 3   modo: vagas / overlays / estático
    Enter       fecha o polígono (igual ao clique direito)
    z           desfaz o último ponto (ou o último polígono do modo atual)
    x           apaga o polígono que está embaixo do mouse (no modo atual);
                uma vaga apagada volta com o mesmo número quando redesenhada
    a / d       volta / avança 1 minuto no vídeo
    j / l       volta / avança 10 minutos
    c           mostra ou esconde os centros das caudas anotadas pelo Eduardo
    s           salva config/regioes.json e config/referencia.png
    h           mostra esta ajuda no terminal
    q ou Esc    sai (se houver mudança não salva, aperte de novo para confirmar)

Dicas
- Marque as vagas na ordem: V1 é a mais próxima da câmera.
- Em cada vaga, contorne a região onde aparece a CAUDA de um avião estacionado
  (é acima dos veículos de solo). Os centros das caudas anotadas mostram onde
  elas costumam ficar.
- Overlays: cubra toda a área que os painéis da live podem ocupar.
- Estático: marque 2 ou 3 áreas sem movimento (prédios, cidade, torre). Elas
  servem para alinhar os outros vídeos com este.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # permite rodar também com "python vagas/definir_regioes.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv.video import LeitorVideo, salvar_imagem, segundos_para_hms, hms_para_segundos
from vagas import regioes

RAIZ = Path(__file__).resolve().parents[1]
PASTA_VIDEOS = RAIZ / "data" / "raw_videos"
CSV_CAUDAS = RAIZ / "data" / "metadata" / "crops_v1.csv"
IMAGEM_REFERENCIA = Path("config") / "referencia.png"

JANELA = "Definir regioes - h para ajuda"
MODOS = {ord("1"): "vagas", ord("2"): "overlays", ord("3"): "estatico"}

COR_CLASSE = {
    "tail_gol": (0, 140, 255),
    "tail_latam": (200, 0, 200),
    "tail_azul": (255, 200, 0),
    "tail_other": (180, 180, 180),
}


def encontrar_video(texto):
    caminho = Path(texto)
    if caminho.exists():
        return caminho
    candidatos = sorted(p for p in PASTA_VIDEOS.glob("*.mp4") if texto.lower() in p.name.lower())
    if len(candidatos) == 1:
        return candidatos[0]
    if not candidatos:
        raise SystemExit(f"Nenhum vídeo em {PASTA_VIDEOS} contém '{texto}'.")
    nomes = "\n  ".join(p.name for p in candidatos)
    raise SystemExit(f"Mais de um vídeo contém '{texto}':\n  {nomes}")


def carregar_centros(video):
    """Centros (x, y, classe) das caudas anotadas neste mesmo vídeo."""
    if not CSV_CAUDAS.exists():
        return []
    with open(CSV_CAUDAS, encoding="utf-8") as f:
        return [
            (float(l["center_x"]), float(l["center_y"]), l["class_name"])
            for l in csv.DictReader(f)
            if l["source_video"] == Path(video).stem
        ]


class Editor:

    def __init__(self, leitor, segundos, cfg, centros, saida):
        self.leitor = leitor
        self.segundos = segundos
        self.quadro = leitor.quadro_em(segundos)
        if self.quadro is None:
            raise SystemExit(f"Não foi possível ler o quadro em {segundos_para_hms(segundos)}.")
        self.cfg = cfg
        self.centros = centros
        self.saida = Path(saida)
        self.modo = "vagas"
        self.atual = []
        self.mouse = None
        self.mostrar_centros = bool(centros)
        self.alterado = False
        self.confirmar_saida = False

    # ---------------- edição ----------------

    def ao_mouse(self, evento, x, y, flags, param):
        self.mouse = (x, y)
        if evento == cv2.EVENT_LBUTTONDOWN:
            self.atual.append([float(x), float(y)])
            self.confirmar_saida = False
        elif evento == cv2.EVENT_RBUTTONDOWN:
            self.fechar_poligono()

    def fechar_poligono(self):
        if len(self.atual) < 3:
            print("Um polígono precisa de pelo menos 3 pontos.")
            return
        if self.modo == "vagas":
            usados = {regioes.numero_vaga(v["id"]) for v in self.cfg["vagas"]}
            numero = next(n for n in range(1, len(usados) + 2) if n not in usados)
            vaga_id = f"V{numero}"
            self.cfg["vagas"].append({"id": vaga_id, "pontos": self.atual})
            self.cfg["vagas"].sort(key=lambda v: regioes.numero_vaga(v["id"]))
            print(f"Vaga {vaga_id} criada.")
        else:
            self.cfg[self.modo].append(self.atual)
            print(f"Polígono de {self.modo} criado ({len(self.cfg[self.modo])} no total).")
        self.atual = []
        self.alterado = True

    def desfazer(self):
        if self.atual:
            self.atual.pop()
        elif self.cfg[self.modo]:
            removido = self.cfg[self.modo].pop()
            nome = removido["id"] if self.modo == "vagas" else f"último de {self.modo}"
            print(f"Removido: {nome}")
            self.alterado = True

    def apagar_sob_mouse(self):
        """Apaga o polígono do modo atual que está embaixo do mouse."""
        if self.mouse is None:
            return
        i = regioes.poligono_sob_ponto(self.cfg, self.modo, *self.mouse)
        if i is None:
            print(f"Nenhum polígono de {self.modo} embaixo do mouse.")
            return
        removido = self.cfg[self.modo].pop(i)
        nome = removido["id"] if self.modo == "vagas" else f"{self.modo} {i + 1}"
        print(f"Apagado: {nome}. Se desenhar de novo, ele volta com o mesmo número.")
        self.alterado = True

    def mudar_tempo(self, delta):
        novo = min(max(self.segundos + delta, 0.0), max(self.leitor.duracao - 1.0, 0.0))
        quadro = self.leitor.quadro_em(novo)
        if quadro is not None:
            self.segundos, self.quadro = novo, quadro

    def salvar(self):
        caminho_img = RAIZ / IMAGEM_REFERENCIA
        salvar_imagem(caminho_img, self.quadro)
        self.cfg["referencia"].update({
            "video": self.leitor.caminho.name,
            "segundos": float(self.segundos),
            "largura": int(self.quadro.shape[1]),
            "altura": int(self.quadro.shape[0]),
            "imagem": IMAGEM_REFERENCIA.as_posix(),
        })
        regioes.salvar(self.cfg, self.saida)
        self.alterado = False
        print(f"Salvo: {self.saida} e {caminho_img}")

    # ---------------- desenho ----------------

    def desenhar(self):
        img = regioes.desenhar(self.quadro, self.cfg)

        if self.mostrar_centros:
            for x, y, classe in self.centros:
                centro = (int(x), int(y))
                cv2.circle(img, centro, 5, (0, 0, 0), -1)
                cv2.circle(img, centro, 4, COR_CLASSE.get(classe, (255, 255, 255)), -1)

        if self.atual:
            pts = np.round(np.asarray(self.atual)).astype(np.int32)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 255, 255), 2, cv2.LINE_AA)
            for x, y in pts:
                cv2.circle(img, (int(x), int(y)), 4, (0, 255, 255), -1)
            if self.mouse is not None:
                cv2.line(img, tuple(int(v) for v in pts[-1]), self.mouse, (0, 255, 255), 1)

        n = {t: len(self.cfg[t]) for t in regioes.TIPOS}
        linha1 = (f"modo: {self.modo.upper()}   tempo {segundos_para_hms(self.segundos)}   "
                  f"vagas {n['vagas']}  overlays {n['overlays']}  estatico {n['estatico']}"
                  + ("   * NAO SALVO" if self.alterado else ""))
        linha2 = ("1/2/3 modo | clique dir. ou Enter fecha | z desfaz | x apaga (mouse em cima) | "
                  "a/d 1 min | j/l 10 min | c centros | s salva | q sai")
        cv2.rectangle(img, (0, 0), (img.shape[1], 46), (0, 0, 0), -1)
        cv2.putText(img, linha1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, linha2, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        return img

    # ---------------- laço principal ----------------

    def rodar(self):
        cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(JANELA, self.quadro.shape[1], self.quadro.shape[0])
        cv2.setMouseCallback(JANELA, self.ao_mouse)

        while True:
            cv2.imshow(JANELA, self.desenhar())
            tecla = cv2.waitKey(20) & 0xFF

            if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == 255:
                continue

            if tecla in MODOS:
                if self.atual:
                    print("Feche ou desfaça o polígono atual antes de trocar de modo.")
                else:
                    self.modo = MODOS[tecla]
            elif tecla in (13, 10):
                self.fechar_poligono()
            elif tecla == ord("z"):
                self.desfazer()
            elif tecla == ord("x"):
                self.apagar_sob_mouse()
            elif tecla in (ord("a"), ord("d"), ord("j"), ord("l")):
                passo = {ord("a"): -60, ord("d"): 60, ord("j"): -600, ord("l"): 600}[tecla]
                self.mudar_tempo(passo)
            elif tecla == ord("c"):
                self.mostrar_centros = not self.mostrar_centros
            elif tecla == ord("s"):
                self.salvar()
            elif tecla == ord("h"):
                print(__doc__)
            elif tecla in (ord("q"), 27):
                if self.alterado and not self.confirmar_saida:
                    print("Há mudanças não salvas. Aperte s para salvar ou q de novo para sair.")
                    self.confirmar_saida = True
                    continue
                break

        if self.alterado:
            rascunho = self.saida.with_name(self.saida.stem + "_rascunho.json")
            regioes.salvar(self.cfg, rascunho)
            print(f"Saiu sem salvar. As mudanças ficaram em {rascunho}")
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Marca vagas, overlays e áreas estáticas.")
    parser.add_argument("--video", required=True, help="caminho ou parte do nome (ex.: 30-07)")
    parser.add_argument("--tempo", default="01:00:00", help="tempo do quadro (hh:mm:ss)")
    parser.add_argument("--saida", default=str(regioes.CAMINHO_PADRAO))
    args = parser.parse_args()

    video = encontrar_video(args.video)
    leitor = LeitorVideo(video)
    segundos = hms_para_segundos(args.tempo)

    saida = Path(args.saida)
    if saida.exists():
        cfg = regioes.carregar(saida)
        print(f"Continuando a configuração existente: {saida}")
        if cfg["referencia"]["video"] != video.name:
            print("Atenção: ela foi feita em outro vídeo "
                  f"({cfg['referencia']['video']}). Os pontos podem não bater com este quadro.")
    else:
        cfg = regioes.nova_configuracao(video, segundos, leitor.largura, leitor.altura,
                                        IMAGEM_REFERENCIA.as_posix())

    centros = carregar_centros(video)
    print(f"Vídeo: {video.name}  ({segundos_para_hms(leitor.duracao)} de duração)")
    print(f"Centros de caudas anotadas neste vídeo: {len(centros)}")
    print("Aperte h na janela para ver os comandos.")

    try:
        Editor(leitor, segundos, cfg, centros, saida).rodar()
    finally:
        leitor.fechar()


if __name__ == "__main__":
    main()
