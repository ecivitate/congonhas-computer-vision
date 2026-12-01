from pathlib import Path
from collections import defaultdict, Counter
from statistics import median
import csv
import re

import cv2
import pytesseract


# ============================================================
# CONFIG
# ============================================================

SECONDS_PER_DAY = 24 * 60 * 60

IMAGES_DIR = Path(
    "data/dataset_v1/congonhas2COCO/images/Train"
)

IMAGES_CSV = Path(
    "data/metadata/images_v1.csv"
)

CLOCK_ROI = (27, 664, 107, 694)

TIME_REGEX = re.compile(
    r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d"
)

OCR_CONFIGS = [
    "--psm 8 -c tessedit_char_whitelist=0123456789:",
    "--psm 6 -c tessedit_char_whitelist=0123456789:",
]

TOLERANCE_SECONDS = 5
ANCHOR_WINDOW = 5
ANCHOR_MIN_SUPPORT = 4


# ============================================================
# TIME
# ============================================================

def hms_to_seconds(value):
    h, m, s = map(int, value.split(":"))
    return h * 3600 + m * 60 + s


def seconds_to_hms(seconds):
    seconds %= SECONDS_PER_DAY

    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60

    return f"{h:02d}:{m:02d}:{s:02d}"


def signed_circular_difference(a, b):
    """
    Diferença a - b considerando a virada de 24h.

    Exemplo:
        00:00:02 - 23:59:58 = +4 s
    """

    return (
        (a - b + SECONDS_PER_DAY // 2)
        % SECONDS_PER_DAY
        - SECONDS_PER_DAY // 2
    )


def circular_difference(a, b):
    return abs(
        signed_circular_difference(a, b)
    )


def get_period(hour):
    """
    Convenção simples dia/noite.

    Ajuste aqui caso prepare_dataset.py utilize
    outra definição.
    """

    return "day" if 6 <= hour < 18 else "night"


# ============================================================
# OCR
# ============================================================

def extract_clock_time(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    x1, y1, x2, y2 = CLOCK_ROI

    crop = image[y1:y2, x1:x2]

    resized = cv2.resize(
        crop,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC,
    )

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY,
    )

    for variant in [resized, gray]:

        for config in OCR_CONFIGS:

            text = pytesseract.image_to_string(
                variant,
                config=config,
            )

            match = TIME_REGEX.search(text)

            if match:
                return match.group(0)

    return None


# ============================================================
# OFFSET
# ============================================================

def calculate_offset(video_time, clock_time):

    video_seconds = hms_to_seconds(
        video_time
    )

    clock_seconds = hms_to_seconds(
        clock_time
    )

    return (
        clock_seconds - video_seconds
    ) % SECONDS_PER_DAY


def find_anchor(rows):
    """
    Procura a primeira janela de 5 OCRs válidos
    em que pelo menos 4 offsets concordem dentro
    de ±TOLERANCE_SECONDS.

    Quando encontra, usa a mediana desses offsets
    como âncora do vídeo.
    """

    window = []

    for row in rows:

        offset = row["_offset"]

        # OCR inválido não participa da janela.
        if offset is None:
            continue

        window.append(offset)

        # Mantém somente os últimos 5 OCRs válidos.
        if len(window) > ANCHOR_WINDOW:
            window.pop(0)

        # Ainda não temos 5 OCRs válidos.
        if len(window) < ANCHOR_WINDOW:
            continue

        # Tenta cada offset da janela como referência.
        for candidate in window:

            matching = [
                offset
                for offset in window
                if circular_difference(
                    offset,
                    candidate,
                ) <= TOLERANCE_SECONDS
            ]

            if len(matching) < ANCHOR_MIN_SUPPORT:
                continue

            # Necessário por causa da virada
            # 23:59:xx -> 00:00:xx.
            reference = matching[0]

            unwrapped = [
                reference
                + signed_circular_difference(
                    offset,
                    reference,
                )
                for offset in matching
            ]

            anchor = round(
                median(unwrapped)
            ) % SECONDS_PER_DAY

            return anchor, len(matching)

    return None, 0


# ============================================================
# PROCESSAMENTO DE UM VÍDEO
# ============================================================

def process_video(rows):

    rows.sort(
        key=lambda row:
            row["_video_seconds"]
    )

    anchor_offset, support = find_anchor(
        rows
    )

    stats = Counter()

    if anchor_offset is None:

        print(
            "  AVISO: nenhuma âncora encontrada."
        )

        # Sem âncora, mantemos somente OCRs que existirem.
        for row in rows:

            clock_time = row["_ocr_time"]

            if clock_time is None:
                row["clock_time"] = ""
                row["hour"] = ""
                row["period"] = ""
                row["ocr_success"] = "False"

                stats["failed"] += 1

            else:
                hour = (
                    hms_to_seconds(clock_time)
                    // 3600
                )

                row["clock_time"] = clock_time
                row["hour"] = str(hour)
                row["period"] = get_period(hour)
                row["ocr_success"] = "True"

                stats["unvalidated"] += 1

        return stats

    print(
        f"  Âncora: "
        f"{seconds_to_hms(anchor_offset)} "
        f"({support} OCRs concordam)"
    )

    # ========================================================
    # Valida todos os frames usando somente o offset
    # ========================================================

    for row in rows:

        expected_seconds = (
            row["_video_seconds"]
            + anchor_offset
        ) % SECONDS_PER_DAY

        expected_time = seconds_to_hms(
            expected_seconds
        )

        ocr_time = row["_ocr_time"]

        # ----------------------------------------------------
        # OCR existe e bate com a âncora
        # ----------------------------------------------------

        if ocr_time is not None:

            ocr_seconds = hms_to_seconds(
                ocr_time
            )

            error = circular_difference(
                ocr_seconds,
                expected_seconds,
            )

            if error <= TOLERANCE_SECONDS:

                final_time = ocr_time

                row["ocr_success"] = "True"

                stats["accepted"] += 1

            else:

                final_time = expected_time

                row["ocr_success"] = "False"

                stats["corrected"] += 1

        # ----------------------------------------------------
        # OCR falhou: inferimos usando timestamp + offset
        # ----------------------------------------------------

        else:

            final_time = expected_time

            row["ocr_success"] = "False"

            stats["inferred"] += 1

        hour = (
            hms_to_seconds(final_time)
            // 3600
        )

        row["clock_time"] = final_time
        row["hour"] = str(hour)
        row["period"] = get_period(hour)

    return stats


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # LÊ images_v1.csv
    # ========================================================

    with IMAGES_CSV.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        fieldnames = reader.fieldnames

        rows = list(reader)

    if not rows:
        raise RuntimeError(
            f"{IMAGES_CSV} está vazio."
        )

    # ========================================================
    # CRIA ÍNDICE filename -> caminho da imagem
    # ========================================================

    image_paths = {
        path.name: path
        for path in IMAGES_DIR.rglob("*")
        if path.is_file()
    }

    # ========================================================
    # OCR
    # ========================================================

    print(
        f"\nExecutando OCR em "
        f"{len(rows)} imagens...\n"
    )

    rows_by_video = defaultdict(list)

    for index, row in enumerate(
        rows,
        start=1,
    ):

        filename = row["filename"]

        image_path = image_paths.get(
            filename
        )

        if image_path is None:
            raise FileNotFoundError(
                f"Imagem não encontrada: "
                f"{filename}"
            )

        ocr_time = extract_clock_time(
            image_path
        )

        video_seconds = hms_to_seconds(
            row["timestamp_video"]
        )

        offset = (
            calculate_offset(
                row["timestamp_video"],
                ocr_time,
            )
            if ocr_time is not None
            else None
        )

        # Dados temporários.
        # Não serão gravados no CSV.
        row["_ocr_time"] = ocr_time
        row["_video_seconds"] = video_seconds
        row["_offset"] = offset

        rows_by_video[
            row["source_video"]
        ].append(row)

        print(
            f"[{index:03d}/{len(rows)}] "
            f"{filename} "
            f"-> {ocr_time}"
        )

    # ========================================================
    # VALIDAÇÃO TEMPORAL
    # ========================================================

    total_stats = Counter()

    print()
    print("=" * 70)
    print("VALIDAÇÃO TEMPORAL")
    print("=" * 70)

    for source_video, video_rows in (
        rows_by_video.items()
    ):

        print()
        print(source_video)

        stats = process_video(
            video_rows
        )

        total_stats.update(
            stats
        )

    # ========================================================
    # SOBRESCREVE images_v1.csv
    #
    # Escrevemos primeiro num arquivo temporário para não
    # corromper o CSV caso algo dê errado durante a escrita.
    # ========================================================

    temp_csv = IMAGES_CSV.with_suffix(
        ".tmp"
    )

    with temp_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                field:
                    row.get(field, "")
                for field in fieldnames
            })

    temp_csv.replace(
        IMAGES_CSV
    )

    # ========================================================
    # RESUMO
    # ========================================================

    print()
    print("=" * 70)
    print("RESULTADO")
    print("=" * 70)

    print(
        f"OCR aceito:     "
        f"{total_stats['accepted']}"
    )

    print(
        f"OCR corrigido:  "
        f"{total_stats['corrected']}"
    )

    print(
        f"Hora inferida:  "
        f"{total_stats['inferred']}"
    )

    print(
        f"Não validado:   "
        f"{total_stats['unvalidated']}"
    )

    print(
        f"Falha:          "
        f"{total_stats['failed']}"
    )

    print()
    print(
        f"CSV atualizado: {IMAGES_CSV}"
    )


if __name__ == "__main__":
    main()