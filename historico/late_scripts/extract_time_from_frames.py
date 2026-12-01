from pathlib import Path
from collections import defaultdict, Counter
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

OUTPUT_CSV = Path(
    "data/metadata/ocr_times_v1.csv"
)

CLOCK_ROI = {
    "x1": 27,
    "y1": 664,
    "x2": 107,
    "y2": 694,
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}

TIMESTAMP_REGEX = re.compile(
    r"__(\d{2})h(\d{2})m(\d{2})s"
)

TIME_REGEX = re.compile(
    r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d"
)

OCR_CONFIGS = [
    (
        "psm8",
        "--psm 8 "
        "-c tessedit_char_whitelist=0123456789:"
    ),
    (
        "psm6",
        "--psm 6 "
        "-c tessedit_char_whitelist=0123456789:"
    ),
]


# ============================================================
# TOLERÂNCIAS
# ============================================================

# Quanto Δclock pode diferir de Δvideo
# para considerarmos dois OCRs vizinhos coerentes.
NEIGHBOR_TOLERANCE_SECONDS = 5

# Quanto um OCR pode diferir do horário esperado
# pelo offset local e ainda ser aceito.
OCR_TOLERANCE_SECONDS = 5

# Se os vizinhos confirmam o OCR, toleramos uma
# diferença maior em relação ao modelo de offset.
#
# Isso resolve casos como aquele deslocamento sistemático
# de 9-15 segundos observado em alguns vídeos.
NEIGHBOR_OVERRIDE_MAX_RESIDUAL = 60

# Dois offsets próximos são considerados pertencentes
# ao mesmo comportamento local.
OFFSET_SUPPORT_TOLERANCE = 10

# Se dois offsets confiáveis vizinhos diferirem mais que isso,
# não interpolamos entre eles: assumimos possível corte/segmento.
SEGMENT_BREAK_SECONDS = 30


# ============================================================
# TIME HELPERS
# ============================================================

def hms_to_seconds(time_string):
    h, m, s = map(
        int,
        time_string.split(":")
    )

    return h * 3600 + m * 60 + s


def seconds_to_hms(seconds):
    seconds %= SECONDS_PER_DAY

    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60

    return f"{h:02d}:{m:02d}:{s:02d}"


def signed_circular_difference(a, b):
    """
    Retorna a diferença assinada a - b
    no intervalo [-12h, +12h).
    """

    diff = (
        a - b + SECONDS_PER_DAY // 2
    ) % SECONDS_PER_DAY

    diff -= SECONDS_PER_DAY // 2

    return diff


def circular_difference(a, b):
    return abs(
        signed_circular_difference(a, b)
    )


# ============================================================
# FILENAME HELPERS
# ============================================================

def extract_video_timestamp(filename):
    match = TIMESTAMP_REGEX.search(
        Path(filename).stem
    )

    if match is None:
        return None

    h, m, s = map(
        int,
        match.groups()
    )

    return (
        h * 3600
        + m * 60
        + s
    )


def extract_source_video(filename):
    stem = Path(filename).stem

    match = TIMESTAMP_REGEX.search(stem)

    if match is None:
        return stem

    return stem[:match.start()]


# ============================================================
# OCR
# ============================================================

def crop_clock(image):
    x1 = CLOCK_ROI["x1"]
    y1 = CLOCK_ROI["y1"]
    x2 = CLOCK_ROI["x2"]
    y2 = CLOCK_ROI["y2"]

    return image[y1:y2, x1:x2]


def preprocess_variants(crop):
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

    return [
        ("resized", resized),
        ("gray", gray),
    ]


def parse_time(text):
    match = TIME_REGEX.search(text)

    if match is None:
        return None

    return match.group(0)


def extract_clock_time(image_path):
    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        return {
            "clock_time": None,
            "ocr_raw": None,
            "ocr_success": False,
            "ocr_variant": None,
            "ocr_config": None,
            "error": "Não foi possível abrir a imagem",
        }

    crop = crop_clock(image)

    attempts = []

    for variant_name, variant in (
        preprocess_variants(crop)
    ):
        for config_name, config in OCR_CONFIGS:

            raw_text = pytesseract.image_to_string(
                variant,
                config=config,
            ).strip()

            clock_time = parse_time(
                raw_text
            )

            attempts.append({
                "variant": variant_name,
                "config": config_name,
                "raw": raw_text,
            })

            if clock_time is not None:
                return {
                    "clock_time": clock_time,
                    "ocr_raw": raw_text,
                    "ocr_success": True,
                    "ocr_variant": variant_name,
                    "ocr_config": config_name,
                    "error": None,
                }

    return {
        "clock_time": None,
        "ocr_raw": str(attempts),
        "ocr_success": False,
        "ocr_variant": None,
        "ocr_config": None,
        "error": None,
    }


# ============================================================
# OFFSET
# ============================================================

def calculate_offset(
    video_timestamp_seconds,
    clock_time
):
    clock_seconds = hms_to_seconds(
        clock_time
    )

    return (
        clock_seconds
        - video_timestamp_seconds
    ) % SECONDS_PER_DAY


# ============================================================
# CONSISTÊNCIA ENTRE DOIS FRAMES
# ============================================================

def pair_time_error(
    first,
    second
):
    """
    Compara:

        delta do relógio OCR
    vs
        delta do timestamp do vídeo

    Se os dois OCRs estiverem corretos,
    isso deve ser próximo de zero.
    """

    if (
        first["clock_time_ocr"] is None
        or second["clock_time_ocr"] is None
    ):
        return None

    video_delta = (
        second["video_timestamp_seconds"]
        - first["video_timestamp_seconds"]
    )

    first_clock = hms_to_seconds(
        first["clock_time_ocr"]
    )

    second_clock = hms_to_seconds(
        second["clock_time_ocr"]
    )

    clock_delta = (
        second_clock
        - first_clock
    ) % SECONDS_PER_DAY

    return circular_difference(
        clock_delta,
        video_delta % SECONDS_PER_DAY,
    )


# ============================================================
# ENCONTRA OCRs CONFIÁVEIS PARA USAR COMO ÂNCORA
# ============================================================

def build_reliable_anchors(
    video_results
):
    """
    Identifica OCRs que parecem confiáveis.

    Usa duas ideias:

    1. Consistência temporal com vizinhos.
    2. Offset parecido com offsets locais próximos.

    Isso evita usar um OCR isolado como:
        15:00 -> 18:00
    como referência para todo o restante.
    """

    valid = [
        result
        for result in video_results
        if result["clock_time_ocr"] is not None
    ]

    if not valid:
        return []

    # --------------------------------------------------------
    # Calcula offset observado
    # --------------------------------------------------------

    for result in valid:
        result["ocr_seconds"] = hms_to_seconds(
            result["clock_time_ocr"]
        )

        result["observed_offset"] = (
            calculate_offset(
                result["video_timestamp_seconds"],
                result["clock_time_ocr"],
            )
        )

        result["neighbor_score"] = 0
        result["offset_support"] = 0

    # --------------------------------------------------------
    # Verifica pares consecutivos de OCR válido
    # --------------------------------------------------------

    for i in range(
        len(valid) - 1
    ):
        first = valid[i]
        second = valid[i + 1]

        error = pair_time_error(
            first,
            second,
        )

        if (
            error is not None
            and error <= NEIGHBOR_TOLERANCE_SECONDS
        ):
            first["neighbor_score"] += 1
            second["neighbor_score"] += 1

    # --------------------------------------------------------
    # Verifica suporte local do offset
    # --------------------------------------------------------

    for i, current in enumerate(valid):

        start = max(
            0,
            i - 3
        )

        end = min(
            len(valid),
            i + 4
        )

        neighbors = valid[
            start:end
        ]

        support = 0

        for other in neighbors:

            if other is current:
                continue

            distance = circular_difference(
                current["observed_offset"],
                other["observed_offset"],
            )

            if (
                distance
                <= OFFSET_SUPPORT_TOLERANCE
            ):
                support += 1

        current[
            "offset_support"
        ] = support

    # --------------------------------------------------------
    # Decide quais são âncoras
    # --------------------------------------------------------

    anchors = []

    for current in valid:

        # Se temos muitos OCRs válidos no vídeo,
        # exigimos um pouco mais de suporte.
        if len(valid) >= 4:
            reliable = (
                current["neighbor_score"] >= 2
                or current["offset_support"] >= 2
            )
        else:
            reliable = (
                current["neighbor_score"] >= 1
                or current["offset_support"] >= 1
            )

        current[
            "anchor_reliable"
        ] = reliable

        if reliable:
            anchors.append(
                current
            )

    # Caso extremo:
    # só existe um OCR válido no vídeo.
    if (
        len(valid) == 1
        and not anchors
    ):
        valid[0][
            "anchor_reliable"
        ] = True

        anchors.append(
            valid[0]
        )

    return anchors


# ============================================================
# CONSISTÊNCIA DO OCR ATUAL COM VIZINHOS
# ============================================================

def check_neighbor_consistency(
    result,
    video_results
):
    """
    Verifica o OCR atual contra o OCR válido
    imediatamente anterior e posterior.

    Retorna:
        consistent
        errors
    """

    if (
        result["clock_time_ocr"]
        is None
    ):
        return None, []

    index = video_results.index(
        result
    )

    previous = None
    following = None

    # --------------------------------------------------------
    # OCR válido anterior
    # --------------------------------------------------------

    for i in range(
        index - 1,
        -1,
        -1
    ):
        if (
            video_results[i][
                "clock_time_ocr"
            ]
            is not None
        ):
            previous = (
                video_results[i]
            )
            break

    # --------------------------------------------------------
    # OCR válido seguinte
    # --------------------------------------------------------

    for i in range(
        index + 1,
        len(video_results)
    ):
        if (
            video_results[i][
                "clock_time_ocr"
            ]
            is not None
        ):
            following = (
                video_results[i]
            )
            break

    errors = []

    if previous is not None:
        error = pair_time_error(
            previous,
            result,
        )

        if error is not None:
            errors.append(
                error
            )

    if following is not None:
        error = pair_time_error(
            result,
            following,
        )

        if error is not None:
            errors.append(
                error
            )

    if not errors:
        return None, []

    # Se temos vizinhos dos dois lados,
    # exigimos que ambos concordem.
    consistent = all(
        error
        <= NEIGHBOR_TOLERANCE_SECONDS
        for error in errors
    )

    return (
        consistent,
        errors
    )


# ============================================================
# OFFSET LOCAL / SEGMENTADO
# ============================================================

def estimate_local_expected_time(
    result,
    anchors
):
    """
    Estima o horário esperado para um frame usando
    as âncoras confiáveis próximas.

    IMPORTANTE:
    O próprio frame nunca é usado como âncora
    para validar seu OCR.
    """

    timestamp = result[
        "video_timestamp_seconds"
    ]

    if timestamp is None:
        return None, None, None

    usable = [
        anchor
        for anchor in anchors
        if anchor["filename"]
        != result["filename"]
    ]

    if not usable:
        return None, None, None

    previous = None
    following = None

    for anchor in usable:

        anchor_timestamp = anchor[
            "video_timestamp_seconds"
        ]

        if (
            anchor_timestamp
            <= timestamp
        ):
            if (
                previous is None
                or anchor_timestamp
                > previous[
                    "video_timestamp_seconds"
                ]
            ):
                previous = anchor

        if (
            anchor_timestamp
            >= timestamp
        ):
            if (
                following is None
                or anchor_timestamp
                < following[
                    "video_timestamp_seconds"
                ]
            ):
                following = anchor

    # ========================================================
    # Temos âncora anterior e posterior
    # ========================================================

    if (
        previous is not None
        and following is not None
    ):

        previous_offset = previous[
            "observed_offset"
        ]

        following_offset = following[
            "observed_offset"
        ]

        offset_change = (
            signed_circular_difference(
                following_offset,
                previous_offset,
            )
        )

        previous_timestamp = previous[
            "video_timestamp_seconds"
        ]

        following_timestamp = following[
            "video_timestamp_seconds"
        ]

        # ----------------------------------------------------
        # Mesmo segmento:
        # interpola o offset.
        # ----------------------------------------------------

        if (
            abs(offset_change)
            <= SEGMENT_BREAK_SECONDS
            and following_timestamp
            != previous_timestamp
        ):

            ratio = (
                timestamp
                - previous_timestamp
            ) / (
                following_timestamp
                - previous_timestamp
            )

            local_offset = (
                previous_offset
                + round(
                    offset_change
                    * ratio
                )
            ) % SECONDS_PER_DAY

            method = "interpolated"

        # ----------------------------------------------------
        # Salto grande:
        # provável mudança de segmento.
        #
        # Não interpolamos entre dois regimes diferentes.
        # Usamos a âncora mais próxima.
        # ----------------------------------------------------

        else:
            distance_previous = abs(
                timestamp
                - previous_timestamp
            )

            distance_following = abs(
                following_timestamp
                - timestamp
            )

            if (
                distance_previous
                <= distance_following
            ):
                local_offset = (
                    previous_offset
                )

                method = (
                    "segment_previous"
                )

            else:
                local_offset = (
                    following_offset
                )

                method = (
                    "segment_next"
                )

    # ========================================================
    # Só temos âncora anterior
    # ========================================================

    elif previous is not None:

        local_offset = previous[
            "observed_offset"
        ]

        method = "previous_anchor"

    # ========================================================
    # Só temos âncora posterior
    # ========================================================

    elif following is not None:

        local_offset = following[
            "observed_offset"
        ]

        method = "next_anchor"

    else:
        return None, None, None

    expected_seconds = (
        timestamp
        + local_offset
    ) % SECONDS_PER_DAY

    expected_time = seconds_to_hms(
        expected_seconds
    )

    return (
        expected_seconds,
        expected_time,
        method,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    image_paths = sorted(
        path
        for path in IMAGES_DIR.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        )
    )

    if not image_paths:
        raise RuntimeError(
            f"Nenhuma imagem encontrada em "
            f"{IMAGES_DIR}"
        )

    total = len(
        image_paths
    )

    print(
        f"\nExecutando OCR em "
        f"{total} imagens...\n"
    )

    # ========================================================
    # PRIMEIRA PASSAGEM
    # Apenas OCR + metadata básica
    # ========================================================

    results = []

    results_by_video = defaultdict(
        list
    )

    for index, image_path in enumerate(
        image_paths,
        start=1,
    ):

        ocr_result = (
            extract_clock_time(
                image_path
            )
        )

        filename = (
            image_path.name
        )

        source_video = (
            extract_source_video(
                filename
            )
        )

        video_timestamp = (
            extract_video_timestamp(
                filename
            )
        )

        result = {
            "image_path":
                image_path,

            "filename":
                filename,

            "source_video":
                source_video,

            "video_timestamp_seconds":
                video_timestamp,

            "clock_time_ocr":
                ocr_result[
                    "clock_time"
                ],

            "ocr_raw":
                ocr_result[
                    "ocr_raw"
                ],

            "ocr_success":
                ocr_result[
                    "ocr_success"
                ],

            "ocr_variant":
                ocr_result[
                    "ocr_variant"
                ],

            "ocr_config":
                ocr_result[
                    "ocr_config"
                ],

            "error":
                ocr_result[
                    "error"
                ],
        }

        results.append(
            result
        )

        results_by_video[
            source_video
        ].append(
            result
        )

        print(
            f"[{index:03d}/{total}] "
            f"{filename} "
            f"-> "
            f"{result['clock_time_ocr']}"
        )

    # ========================================================
    # Ordena cada vídeo pelo timestamp
    # ========================================================

    for source_video in (
        results_by_video
    ):
        results_by_video[
            source_video
        ].sort(
            key=lambda item:
                item[
                    "video_timestamp_seconds"
                ]
        )

    # ========================================================
    # DESCOBRE ÂNCORAS POR VÍDEO
    # ========================================================

    anchors_by_video = {}

    print()
    print("=" * 70)
    print("ÂNCORAS TEMPORAIS")
    print("=" * 70)

    for (
        source_video,
        video_results
    ) in results_by_video.items():

        anchors = (
            build_reliable_anchors(
                video_results
            )
        )

        anchors_by_video[
            source_video
        ] = anchors

        valid_count = sum(
            result[
                "clock_time_ocr"
            ]
            is not None
            for result
            in video_results
        )

        print()
        print(source_video)

        print(
            f"  Frames:       "
            f"{len(video_results)}"
        )

        print(
            f"  OCR válido:   "
            f"{valid_count}"
        )

        print(
            f"  Âncoras:      "
            f"{len(anchors)}"
        )

        if anchors:
            print(
                "  Offsets das âncoras:"
            )

            for anchor in anchors:

                print(
                    "   ",
                    seconds_to_hms(
                        anchor[
                            "observed_offset"
                        ]
                    ),
                    anchor[
                        "clock_time_ocr"
                    ],
                    anchor[
                        "filename"
                    ],
                )

    # ========================================================
    # SEGUNDA PASSAGEM
    # Validação temporal
    # ========================================================

    counters = Counter()

    final_results = []

    print()
    print("=" * 70)
    print("VALIDAÇÃO TEMPORAL")
    print("=" * 70)

    for (
        source_video,
        video_results
    ) in results_by_video.items():

        anchors = anchors_by_video[
            source_video
        ]

        print()
        print(
            f"VIDEO: {source_video}"
        )
        print("-" * 70)

        for result in video_results:

            (
                expected_seconds,
                expected_time,
                expected_method,
            ) = estimate_local_expected_time(
                result,
                anchors,
            )

            (
                neighbor_consistent,
                neighbor_errors,
            ) = check_neighbor_consistency(
                result,
                video_results,
            )

            ocr_time = result[
                "clock_time_ocr"
            ]

            # =================================================
            # Não conseguimos estimar horário
            # =================================================

            if expected_seconds is None:

                final_time = ocr_time
                residual = None
                status = "unvalidated"

            # =================================================
            # OCR falhou
            # =================================================

            elif ocr_time is None:

                final_time = (
                    expected_time
                )

                residual = None

                status = "inferred"

            else:

                ocr_seconds = (
                    hms_to_seconds(
                        ocr_time
                    )
                )

                residual = (
                    circular_difference(
                        ocr_seconds,
                        expected_seconds,
                    )
                )

                # =============================================
                # Bate diretamente com offset local
                # =============================================

                if (
                    residual
                    <= OCR_TOLERANCE_SECONDS
                ):

                    final_time = (
                        ocr_time
                    )

                    status = (
                        "accepted"
                    )

                # =============================================
                # Offset local discorda um pouco,
                # MAS a sequência temporal confirma o OCR.
                #
                # Exemplo:
                #
                # video:
                # 00:10:23 -> 08:34:57
                # 00:30:58 -> 08:55:32
                #
                # delta video = delta clock
                #
                # Então mantemos o OCR.
                # =============================================

                elif (
                    neighbor_consistent
                    is True
                    and residual
                    <= NEIGHBOR_OVERRIDE_MAX_RESIDUAL
                ):

                    final_time = (
                        ocr_time
                    )

                    status = (
                        "accepted_neighbors"
                    )

                # =============================================
                # OCR válido sintaticamente,
                # porém incoerente temporalmente.
                # =============================================

                else:

                    final_time = (
                        expected_time
                    )

                    status = (
                        "corrected"
                    )

            counters[
                status
            ] += 1

            result.update({
                "clock_time_expected":
                    expected_time,

                "expected_method":
                    expected_method,

                "clock_time_final":
                    final_time,

                "ocr_status":
                    status,

                "ocr_residual_seconds":
                    residual,

                "neighbor_consistent":
                    neighbor_consistent,

                "neighbor_errors":
                    neighbor_errors,

                "anchor_reliable":
                    result.get(
                        "anchor_reliable",
                        False,
                    ),
            })

            final_results.append(
                result
            )

            print(
                f"\n"
                f"{result['filename']}\n"
                f"  OCR:          "
                f"{ocr_time}\n"
                f"  Esperado:     "
                f"{expected_time}\n"
                f"  Final:        "
                f"{final_time}\n"
                f"  Status:       "
                f"{status}\n"
                f"  Residual:     "
                f"{residual}\n"
                f"  Vizinhos OK:  "
                f"{neighbor_consistent}\n"
                f"  Erros viz.:   "
                f"{neighbor_errors}\n"
                f"  Método:       "
                f"{expected_method}"
            )

    # ========================================================
    # SALVA CSV
    # ========================================================

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "filename",
        "source_video",
        "video_timestamp",
        "clock_time_ocr",
        "clock_time_expected",
        "clock_time_final",
        "ocr_status",
        "ocr_residual_seconds",
        "neighbor_consistent",
        "neighbor_errors",
        "expected_method",
        "anchor_reliable",
        "observed_offset",
        "ocr_variant",
        "ocr_config",
        "ocr_raw",
    ]

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for result in final_results:

            writer.writerow({
                "filename":
                    result[
                        "filename"
                    ],

                "source_video":
                    result[
                        "source_video"
                    ],

                "video_timestamp":
                    (
                        seconds_to_hms(
                            result[
                                "video_timestamp_seconds"
                            ]
                        )
                        if result[
                            "video_timestamp_seconds"
                        ]
                        is not None
                        else None
                    ),

                "clock_time_ocr":
                    result[
                        "clock_time_ocr"
                    ],

                "clock_time_expected":
                    result[
                        "clock_time_expected"
                    ],

                "clock_time_final":
                    result[
                        "clock_time_final"
                    ],

                "ocr_status":
                    result[
                        "ocr_status"
                    ],

                "ocr_residual_seconds":
                    result[
                        "ocr_residual_seconds"
                    ],

                "neighbor_consistent":
                    result[
                        "neighbor_consistent"
                    ],

                "neighbor_errors":
                    str(
                        result[
                            "neighbor_errors"
                        ]
                    ),

                "expected_method":
                    result[
                        "expected_method"
                    ],

                "anchor_reliable":
                    result[
                        "anchor_reliable"
                    ],

                "observed_offset":
                    (
                        seconds_to_hms(
                            result["observed_offset"]
                        )
                        if result.get("observed_offset")
                        is not None
                        else None
                    ),

                "ocr_variant":
                    result[
                        "ocr_variant"
                    ],

                "ocr_config":
                    result[
                        "ocr_config"
                    ],

                "ocr_raw":
                    result[
                        "ocr_raw"
                    ],
            })

    # ========================================================
    # RESUMO
    # ========================================================

    print()
    print("=" * 70)
    print("RESULTADO FINAL")
    print("=" * 70)

    print(
        f"Total: "
        f"{total}"
    )

    for status in [
        "accepted",
        "accepted_neighbors",
        "corrected",
        "inferred",
        "unvalidated",
    ]:

        count = counters[
            status
        ]

        percentage = (
            count
            / total
            * 100
        )

        print(
            f"{status:20s}: "
            f"{count:3d} "
            f"({percentage:6.2f}%)"
        )

    direct_correct = (
        counters["accepted"]
        + counters[
            "accepted_neighbors"
        ]
    )

    print()
    print(
        "OCR aceito após validação temporal: "
        f"{direct_correct}/{total} "
        f"({direct_correct / total * 100:.2f}%)"
    )

    print()
    print(
        f"CSV salvo em:"
    )

    print(
        OUTPUT_CSV
    )


if __name__ == "__main__":
    main()