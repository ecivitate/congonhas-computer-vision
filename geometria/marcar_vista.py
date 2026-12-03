"""
Ferramenta para ligar a imagem da câmera à vista de cima (print de satélite).

Rode a partir da raiz do repositório:

    python -m geometria.marcar_vista --satelite caminho/do/print.png   (primeira vez)
    python -m geometria.marcar_vista                                    (continua)

A janela mostra o quadro de referência da câmera (esquerda) e o print (direita).

Modo 1 - pares de pontos (para a homografia)
    Clique um ponto NO CHÃO na câmera e depois o MESMO ponto no print.
    Bons pontos: cantos de faixas pintadas, cruzamentos de linhas do pátio,
    a base de um poste, o canto do prédio do píer rente ao chão.
    Não use a cauda nem o topo dos aviões (estão no alto, a homografia é do chão).
    Marque de 6 a 12 pares bem espalhados (perto e longe da câmera).
    A partir de 4 pares aparece a homografia: no print, o "x" é onde o ponto da
    câmera foi parar; o erro de cada par (deixando ele de fora) aparece ao lado.
    Par com erro bem maior que os outros: apague (x) e marque de novo.

Modo 2 - vagas na vista de cima
    Contorne no print a área de cada vaga (V1 é a mais próxima da câmera).
    Clique direito ou Enter fecha o polígono.

Teclado
    1 / 2      modo pares / vagas
    z          desfaz o último ponto (ou o último par / polígono)
    x          apaga o par ou a vaga embaixo do mouse
    w          mostra a câmera projetada na vista de cima (perspectiva inversa)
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
from geometria.homografia import erros_de_reprojecao, estimar_homografia, transformar_imagem, validacao_cruzada
from vagas import regioes

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_VISTA = RAIZ / "config" / "vista_cima.json"
IMAGEM_SATELITE = Path("config") / "satelite.png"
JANELA = "Vista de cima - h para ajuda"
LARGURA_MAXIMA = 1500   # use --altura menor se a janela não couber na tela

COR_PAR = (0, 255, 255)
COR_PROJECAO = (255, 0, 255)
COR_VAGA = (0, 220, 0)
COR_ATUAL = (0, 165, 255)


class MarcadorVista:
    def __init__(self, camera, satelite, cfg, ids_vagas, altura=None):
        self.camera, self.satelite = camera, satelite
        self.cfg = cfg
        self.ids_vagas = ids_vagas
        hc, wc = camera.shape[:2]
        hs, ws = satelite.shape[:2]
        if altura is None:
            altura = min(720, int(LARGURA_MAXIMA / (wc / hc + ws / hs)))
        self.esc_cam = altura / hc
        self.esc_sat = altura / hs
        self.larg_cam = int(round(wc * self.esc_cam))
        self.altura = altura
        self.modo = "pares"
        self.pendente = None          # ponto da câmera esperando o par no print
        self.atual = []               # polígono de vaga em construção (coords do print)
        self.mouse = (0, 0)
        self.alterado = False
        self.H = None
        self.erros = None
        self.recalcular()

    # ---------------- coordenadas ----------------

    def para_imagem(self, x, y):
        """Clique na janela -> ('camera' | 'satelite', x, y) em pixels da imagem original."""
        if x < self.larg_cam:
            return "camera", x / self.esc_cam, y / self.esc_cam
        return "satelite", (x - self.larg_cam) / self.esc_sat, y / self.esc_sat

    def na_janela(self, lado, x, y):
        if lado == "camera":
            return int(round(x * self.esc_cam)), int(round(y * self.esc_cam))
        return int(round(x * self.esc_sat + self.larg_cam)), int(round(y * self.esc_sat))

    # ---------------- edição ----------------

    def recalcular(self):
        pares = self.cfg["pares"]
        self.H, self.erros = None, None
        if len(pares) >= 4:
            cam = np.array([p[0] for p in pares])
            sat = np.array([p[1] for p in pares])
            try:
                self.H = estimar_homografia(cam, sat)
                self.erros = validacao_cruzada(cam, sat) if len(pares) >= 5 else erros_de_reprojecao(self.H, cam, sat)
            except (ValueError, np.linalg.LinAlgError):
                self.H = None

    def clicar(self, x, y):
        lado, xi, yi = self.para_imagem(x, y)
        if self.modo == "pares":
            if self.pendente is None:
                if lado != "camera":
                    print("Comece o par pela câmera (lado esquerdo).")
                    return
                self.pendente = [round(xi, 1), round(yi, 1)]
            else:
                if lado != "satelite":
                    print("Agora clique o mesmo ponto no print (lado direito).")
                    return
                self.cfg["pares"].append([self.pendente, [round(xi, 1), round(yi, 1)]])
                self.pendente = None
                self.alterado = True
                self.recalcular()
                self.mostrar_erros()
        else:
            if lado != "satelite":
                print("As vagas são marcadas no print (lado direito).")
                return
            self.atual.append([round(xi, 1), round(yi, 1)])

    def proximo_id(self):
        usados = {v["id"] for v in self.cfg["vagas"]}
        livres = [v for v in self.ids_vagas if v not in usados]
        if livres:
            return livres[0]
        return f"V{max([regioes.numero_vaga(v) for v in usados] + [0]) + 1}"

    def fechar_poligono(self):
        if self.modo != "vagas":
            return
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
        if self.modo == "pares":
            if self.pendente is not None:
                self.pendente = None
            elif self.cfg["pares"]:
                self.cfg["pares"].pop()
                self.alterado = True
                self.recalcular()
        else:
            if self.atual:
                self.atual.pop()
            elif self.cfg["vagas"]:
                self.cfg["vagas"].pop()
                self.alterado = True

    def apagar_sob_mouse(self):
        lado, xi, yi = self.para_imagem(*self.mouse)
        if self.modo == "pares":
            melhor, dist = None, 15 / (self.esc_cam if lado == "camera" else self.esc_sat)
            for i, (pc, ps) in enumerate(self.cfg["pares"]):
                px, py = pc if lado == "camera" else ps
                d = ((px - xi) ** 2 + (py - yi) ** 2) ** 0.5
                if d < dist:
                    melhor, dist = i, d
            if melhor is not None:
                self.cfg["pares"].pop(melhor)
                self.alterado = True
                self.recalcular()
                print(f"Par {melhor + 1} apagado.")
        elif lado == "satelite":
            for i, v in enumerate(self.cfg["vagas"]):
                pts = np.array(v["pontos"], dtype=np.float32)
                if cv2.pointPolygonTest(pts, (float(xi), float(yi)), False) >= 0:
                    self.cfg["vagas"].pop(i)
                    self.alterado = True
                    print(f"{v['id']} apagada (volta com o mesmo número quando redesenhada).")
                    return

    def mostrar_erros(self):
        if self.erros is None:
            faltam = 4 - len(self.cfg["pares"])
            print(f"{len(self.cfg['pares'])} pares. Faltam {faltam} para a homografia.")
            return
        tipo = "deixando cada par de fora" if len(self.cfg["pares"]) >= 5 else "com todos os pares"
        print(f"{len(self.cfg['pares'])} pares. Erro {tipo}: média {self.erros.mean():.1f} px, "
              f"pior par {int(np.argmax(self.erros)) + 1} ({self.erros.max():.1f} px)")

    # ---------------- saída ----------------

    def salvar(self):
        cfg = dict(self.cfg)
        if self.H is not None:
            cfg["H"] = self.H.tolist()
            cfg["erro_medio_px"] = float(self.erros.mean())
        CAMINHO_VISTA.parent.mkdir(parents=True, exist_ok=True)
        CAMINHO_VISTA.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        self.alterado = False
        print(f"Salvo em {CAMINHO_VISTA.name} ({len(cfg['pares'])} pares, {len(cfg['vagas'])} vagas).")

    def projecao(self):
        """Câmera projetada no print (metade câmera, metade satélite)."""
        if self.H is None:
            print("Marque pelo menos 4 pares antes.")
            return None
        hs, ws = self.satelite.shape[:2]
        proj, mascara = transformar_imagem(self.camera, self.H, ws, hs)
        mistura = self.satelite.copy()
        mistura[mascara] = (0.5 * self.satelite[mascara] + 0.5 * proj[mascara]).astype(np.uint8)
        return mistura

    def desenhar(self):
        cam = cv2.resize(self.camera, (self.larg_cam, self.altura), interpolation=cv2.INTER_AREA)
        sat = cv2.resize(self.satelite, (int(round(self.satelite.shape[1] * self.esc_sat)), self.altura),
                         interpolation=cv2.INTER_AREA if self.esc_sat < 1 else cv2.INTER_LINEAR)
        tela = np.hstack([cam, sat])
        cv2.line(tela, (self.larg_cam, 0), (self.larg_cam, self.altura), (255, 255, 255), 2)

        for v in self.cfg["vagas"]:
            pts = np.array([self.na_janela("satelite", *p) for p in v["pontos"]], np.int32)
            cv2.polylines(tela, [pts], True, COR_VAGA, 2, cv2.LINE_AA)
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(tela, v["id"], (cx - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(tela, v["id"], (cx - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_VAGA, 1, cv2.LINE_AA)
        if self.atual:
            pts = np.array([self.na_janela("satelite", *p) for p in self.atual], np.int32)
            cv2.polylines(tela, [pts], False, COR_ATUAL, 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(tela, tuple(int(c) for c in p), 3, COR_ATUAL, -1)

        for i, (pc, ps) in enumerate(self.cfg["pares"]):
            a = self.na_janela("camera", *pc)
            b = self.na_janela("satelite", *ps)
            for p in (a, b):
                cv2.circle(tela, p, 4, COR_PAR, -1, cv2.LINE_AA)
                cv2.putText(tela, str(i + 1), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COR_PAR, 1, cv2.LINE_AA)
            if self.H is not None:
                proj = self.H @ np.array([pc[0], pc[1], 1.0])
                q = self.na_janela("satelite", proj[0] / proj[2], proj[1] / proj[2])
                cv2.drawMarker(tela, q, COR_PROJECAO, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
                cv2.line(tela, b, q, COR_PROJECAO, 1, cv2.LINE_AA)
                if self.erros is not None:
                    cv2.putText(tela, f"{self.erros[i]:.0f}", (b[0] + 5, b[1] + 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, COR_PROJECAO, 1, cv2.LINE_AA)
        if self.pendente is not None:
            p = self.na_janela("camera", *self.pendente)
            cv2.circle(tela, p, 6, COR_ATUAL, 2, cv2.LINE_AA)

        if self.modo == "pares":
            texto = "MODO PARES: " + ("clique o ponto no print" if self.pendente else "clique um ponto no chao da camera")
            if self.erros is not None:
                texto += f" | erro medio {self.erros.mean():.1f} px"
        else:
            texto = f"MODO VAGAS: contorne {self.proximo_id()} no print (clique direito fecha)"
        cv2.rectangle(tela, (0, 0), (tela.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(tela, texto + "   [h ajuda]", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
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
            if tecla == ord("1"):
                self.modo = "pares"
            elif tecla == ord("2"):
                self.modo, self.pendente = "vagas", None
            elif tecla in (13, 10):
                self.fechar_poligono()
            elif tecla == ord("z"):
                self.desfazer()
            elif tecla == ord("x"):
                self.apagar_sob_mouse()
            elif tecla == ord("s"):
                self.salvar()
            elif tecla == ord("w"):
                mistura = self.projecao()
                if mistura is not None:
                    cv2.imshow("Camera projetada na vista de cima", mistura)
            elif tecla == ord("h"):
                print(__doc__)
        cv2.destroyAllWindows()


def carregar_ou_criar(satelite_novo=None):
    if CAMINHO_VISTA.exists():
        cfg = json.loads(CAMINHO_VISTA.read_text(encoding="utf-8"))
    else:
        cfg = {"satelite": str(IMAGEM_SATELITE).replace("\\", "/"), "pares": [], "vagas": []}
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
        if cfg["pares"] or cfg["vagas"]:
            print("Atenção: o print mudou; confira os pares e as vagas já marcados (ou apague e marque de novo).")
    if not (RAIZ / cfg["satelite"]).exists():
        raise SystemExit("Falta o print de satélite. Rode com --satelite caminho/do/print.png")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Liga a câmera à vista de cima (homografia).")
    parser.add_argument("--satelite", help="print da vista de cima (copiado para config/satelite.png)")
    parser.add_argument("--altura", type=int, default=None, help="altura da janela em pixels")
    args = parser.parse_args()

    cfg_regioes = regioes.carregar()
    camera = ler_imagem(RAIZ / cfg_regioes["referencia"]["imagem"])
    cfg = carregar_ou_criar(args.satelite)
    satelite = ler_imagem(RAIZ / cfg["satelite"])
    ids = [v["id"] for v in cfg_regioes["vagas"]]
    MarcadorVista(camera, satelite, cfg, ids, args.altura).rodar()


if __name__ == "__main__":
    main()
