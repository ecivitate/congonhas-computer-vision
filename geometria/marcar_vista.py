"""
Ferramenta para marcar os polígonos das vagas na vista de cima (print de satélite).

Rode a partir da raiz do repositório:

    python -m geometria.marcar_vista --satelite caminho/do/print.png   (primeira vez)
    python -m geometria.marcar_vista                                    (continua)

Contorne no print a área de cada vaga (V1 é a mais próxima da câmera).
Clique direito ou Enter fecha o polígono.

Teclado
    z          desfaz o último ponto (ou o último polígono)
    x          apaga a vaga embaixo do mouse
    s          salva config/vista_cima.json
    h          ajuda
    q ou Esc   sai (com mudança não salva, aperte de novo para confirmar)
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cv.video import ler_imagem, salvar_imagem
from vagas import regioes

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_VISTA = RAIZ / "config" / "vista_cima.json"
IMAGEM_SATELITE = Path("config") / "satelite.png"
JANELA = "Vista de cima - h para ajuda"

COR_VAGA = (0, 220, 0)
COR_ATUAL = (0, 165, 255)


class MarcadorVista:
    def __init__(self, satelite, cfg, ids_vagas, altura=None):
        self.satelite = satelite
        self.cfg = cfg
        self.ids_vagas = ids_vagas
        hs, ws = satelite.shape[:2]
        if altura is None:
            altura = min(720, hs)
        self.escala = altura / hs
        self.altura = altura
        self.largura = int(round(ws * self.escala))
        self.atual = []
        self.mouse = (0, 0)
        self.alterado = False

    def para_imagem(self, x, y):
        return x / self.escala, y / self.escala

    def na_janela(self, x, y):
        return int(round(x * self.escala)), int(round(y * self.escala))

    def proximo_id(self):
        usados = {v["id"] for v in self.cfg["vagas"]}
        livres = [v for v in self.ids_vagas if v not in usados]
        if livres:
            return livres[0]
        return f"V{max([regioes.numero_vaga(v) for v in usados] + [0]) + 1}"

    def clicar(self, x, y):
        xi, yi = self.para_imagem(x, y)
        self.atual.append([round(xi, 1), round(yi, 1)])

    def fechar_poligono(self):
        if len(self.atual) < 3:
            print("O polígono precisa de pelo menos 3 pontos.")
            return
        vaga = self.proximo_id()
        self.cfg["vagas"].append({"id": vaga, "pontos": self.atual})
        self.cfg["vagas"].sort(key=lambda v: regioes.numero_vaga(v["id"]))
        self.atual = []
        self.alterado = True
        print(f"{vaga} marcada.")

    def desfazer(self):
        if self.atual:
            self.atual.pop()
        elif self.cfg["vagas"]:
            self.cfg["vagas"].pop()
            self.alterado = True

    def apagar_sob_mouse(self):
        xi, yi = self.para_imagem(*self.mouse)
        for i, v in enumerate(self.cfg["vagas"]):
            pts = np.array(v["pontos"], dtype=np.float32)
            if cv2.pointPolygonTest(pts, (float(xi), float(yi)), False) >= 0:
                self.cfg["vagas"].pop(i)
                self.alterado = True
                print(f"{v['id']} apagada (volta com o mesmo número quando redesenhada).")
                return

    def salvar(self):
        cfg = {"satelite": self.cfg["satelite"], "vagas": self.cfg["vagas"]}
        CAMINHO_VISTA.parent.mkdir(parents=True, exist_ok=True)
        CAMINHO_VISTA.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        self.alterado = False
        print(f"Salvo em {CAMINHO_VISTA.name} ({len(cfg['vagas'])} vagas).")

    def desenhar(self):
        tela = cv2.resize(self.satelite, (self.largura, self.altura),
                          interpolation=cv2.INTER_AREA if self.escala < 1 else cv2.INTER_LINEAR)
        for v in self.cfg["vagas"]:
            pts = np.array([self.na_janela(*p) for p in v["pontos"]], np.int32)
            cv2.polylines(tela, [pts], True, COR_VAGA, 2, cv2.LINE_AA)
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(tela, v["id"], (cx - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(tela, v["id"], (cx - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_VAGA, 1, cv2.LINE_AA)
        if self.atual:
            pts = np.array([self.na_janela(*p) for p in self.atual], np.int32)
            cv2.polylines(tela, [pts], False, COR_ATUAL, 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(tela, tuple(int(c) for c in p), 3, COR_ATUAL, -1)

        texto = f"Contorne {self.proximo_id()} (clique direito fecha)  [s salva, h ajuda]"
        cv2.rectangle(tela, (0, 0), (tela.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(tela, texto, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return tela

    def ao_mouse(self, evento, x, y, flags, param):
        self.mouse = (x, y)
        if evento == cv2.EVENT_LBUTTONDOWN:
            self.clicar(x, y)
        elif evento == cv2.EVENT_RBUTTONDOWN:
            self.fechar_poligono()

    def rodar(self):
        cv2.namedWindow(JANELA, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(JANELA, self.ao_mouse)
        print(__doc__)
        confirmar_saida = False
        while True:
            cv2.imshow(JANELA, self.desenhar())
            tecla = cv2.waitKey(20) & 0xFF
            if tecla == 255:
                continue
            if tecla in (ord("q"), 27):
                if self.alterado and not confirmar_saida:
                    print("Há mudanças não salvas: s salva; q de novo sai sem salvar.")
                    confirmar_saida = True
                    continue
                break
            confirmar_saida = False
            if tecla in (13, 10):
                self.fechar_poligono()
            elif tecla == ord("z"):
                self.desfazer()
            elif tecla == ord("x"):
                self.apagar_sob_mouse()
            elif tecla == ord("s"):
                self.salvar()
            elif tecla == ord("h"):
                print(__doc__)
        cv2.destroyAllWindows()


def carregar_ou_criar(satelite_novo=None):
    if CAMINHO_VISTA.exists():
        cfg = json.loads(CAMINHO_VISTA.read_text(encoding="utf-8"))
        cfg = {"satelite": cfg["satelite"], "vagas": cfg.get("vagas", [])}
    else:
        cfg = {"satelite": str(IMAGEM_SATELITE).replace("\\", "/"), "vagas": []}
    if satelite_novo:
        origem = Path(satelite_novo)
        if not origem.exists():
            raise SystemExit(f"Imagem não encontrada: {origem}")
        destino = RAIZ / IMAGEM_SATELITE
        destino.parent.mkdir(parents=True, exist_ok=True)
        if origem.suffix.lower() == ".png":
            shutil.copyfile(origem, destino)
        else:
            salvar_imagem(destino, ler_imagem(origem))
        cfg["satelite"] = str(IMAGEM_SATELITE).replace("\\", "/")
        if cfg["vagas"]:
            print("Atenção: o print mudou; confira as vagas já marcadas (ou apague e marque de novo).")
    if not (RAIZ / cfg["satelite"]).exists():
        raise SystemExit("Falta o print de satélite. Rode com --satelite caminho/do/print.png")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Marca os polígonos das vagas no print de satélite.")
    parser.add_argument("--satelite", help="print da vista de cima (copiado para config/satelite.png)")
    parser.add_argument("--altura", type=int, default=None, help="altura da janela em pixels")
    args = parser.parse_args()

    cfg_regioes = regioes.carregar()
    cfg = carregar_ou_criar(args.satelite)
    satelite = ler_imagem(RAIZ / cfg["satelite"])
    ids = [v["id"] for v in cfg_regioes["vagas"]]
    MarcadorVista(satelite, cfg, ids, args.altura).rodar()


if __name__ == "__main__":
    main()
