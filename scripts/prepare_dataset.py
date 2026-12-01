from pathlib import Path
from collections import Counter, defaultdict
import json
import re

import pandas as pd
from PIL import Image


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"

DATASET_DIR = (
    DATA_DIR
    / "dataset_v1"
    / "congonhas2COCO"
)

ANNOTATIONS_PATH = (
    DATASET_DIR
    / "annotations"
    / "instances_Train.json"
)

IMAGES_DIR = DATASET_DIR / "images"
CROPS_DIR = DATASET_DIR / "crops_pad-5"

METADATA_DIR = DATA_DIR / "metadata"

IMAGES_METADATA_PATH = (
    METADATA_DIR
    / "images_v1.csv"
)

CROPS_METADATA_PATH = (
    METADATA_DIR
    / "crops_v1.csv"
)


# ============================================================
# CONFIG
# ============================================================

CROP_PADDING = -0.05  

SMALL_MAX_AREA = 1500
MEDIUM_MAX_AREA = 3600


# ============================================================
# HELPERS
# ============================================================

TIMESTAMP_REGEX = re.compile(
    r"__(\d{2})h(\d{2})m(\d{2})s$"
)


def parse_filename(filename: str):
    """
    Exemplo:

    video1BQ__05h29m40s.jpg

    retorna:
        source_video = video1BQ
        timestamp_video = 05:29:40
    """

    stem = Path(filename).stem

    match = TIMESTAMP_REGEX.search(stem)

    if not match:
        return stem, None

    hour, minute, second = match.groups()

    timestamp = f"{hour}:{minute}:{second}"

    source_video = stem[:match.start()]

    return source_video, timestamp


def classify_size(area: float) -> str:
    if area < SMALL_MAX_AREA:
        return "small"

    if area < MEDIUM_MAX_AREA:
        return "medium"

    return "large"


def padded_bbox(
    x,
    y,
    width,
    height,
    image_width,
    image_height,
    padding=CROP_PADDING,
):
    """
    Adiciona padding percentual e garante
    que o crop não saia da imagem.
    """

    pad_x = width * padding
    pad_y = height * padding

    x1 = max(0, int(x - pad_x))
    y1 = max(0, int(y - pad_y))

    x2 = min(
        image_width,
        int(x + width + pad_x)
    )

    y2 = min(
        image_height,
        int(y + height + pad_y)
    )

    return x1, y1, x2, y2

# ============================================================
# SPLIT
# ============================================================

SPLIT_BY_VIDEO = {
    # Preencher depois de ver os source_video existentes.
    #
    # Exemplo:
    #
    # "video1BQ": "test",
    # "outro_video": "train",
    # "outro_video_2": "val",
    "video1BQ": "test",
    "YTDown.com_YouTube_14-08-26-CGH-2-Congonhas-SP-Ao-Vivo-SBSP_Media_6nJ0LWZ04J8_002_720p": "val",
    "YTDown.com_YouTube_15-08-26-CGH-2-Congonhas-SP-Ao-Vivo-SBSP_Media_3_8LqoDrFw_002_720p": "train",
    "YTDown.com_YouTube_17-08-26-CGH-2-Congonhas-SP-Ao-Vivo-SBSP_Media_-2fb-WevwTo_002_720p": "train",
    "YTDown.com_YouTube_30-07-26-CGH-2-Congonhas-SP-Ao-Vivo-SBSP_Media_UsGtINOvt7I_002_720p": "train",
    "YTDown.com_YouTube_SBSP-LIVE-2-Aeroporto-de-Sao-Paulo-Congo_Media_0cr-gREJfb0_002_720p": "train",
    "YTDown.com_YouTube_SBSP-LIVE-2-Aeroporto-de-Sao-Paulo-Congo_Media_NcKbKdFaKYE_002_720p": "train",
    "YTDown.com_YouTube_SBSP-LIVE-2-Aeroporto-de-Sao-Paulo-Congo_Media_ZzA4QCijvPg_002_720p": "train",


}

# ============================================================
# LOAD COCO
# ============================================================

def load_coco():
    with open(
        ANNOTATIONS_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)

def build_image_index():
    """
    Permite localizar uma imagem pelo filename,
    inclusive se houver subpastas dentro de images/.
    """

    valid_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
    }

    paths = [
        path
        for path in IMAGES_DIR.rglob("*")
        if path.suffix.lower() in valid_extensions
    ]

    return {
        path.name: path
        for path in paths
    }

# ============================================================
# PREPARE DATASET
# ============================================================

def main():
    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CROPS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    coco = load_coco()

    categories = {
        category["id"]: category["name"]
        for category in coco["categories"]
    }

    images_by_id = {
        image["id"]: image
        for image in coco["images"]
    }

    annotations_by_image = defaultdict(list)

    for annotation in coco["annotations"]:
        annotations_by_image[
            annotation["image_id"]
        ].append(annotation)

    image_index = build_image_index()

    # --------------------------------------------------------
    # Descobre os vídeos existentes
    # --------------------------------------------------------

    source_videos = set()

    for image_data in coco["images"]:
        source_video, _ = parse_filename(
            image_data["file_name"]
        )

        source_videos.add(source_video)

    print("\nSource videos encontrados:")

    for video in sorted(source_videos):
        split = SPLIT_BY_VIDEO.get(
            video,
            "UNASSIGNED"
        )

        print(
            f"  {video} -> {split}"
        )

    unassigned = [
        video
        for video in source_videos
        if video not in SPLIT_BY_VIDEO
    ]

    if unassigned:
        print()
        print(
            "Existem vídeos sem split definido."
        )
        print(
            "Preencha SPLIT_BY_VIDEO e rode novamente."
        )

        return

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    image_rows = []
    crop_rows = []

    # --------------------------------------------------------
    # Percorre cada imagem
    # --------------------------------------------------------

    for image_data in coco["images"]:

        image_id = image_data["id"]
        filename = image_data["file_name"]

        image_width = image_data["width"]
        image_height = image_data["height"]

        source_video, timestamp_video = (
            parse_filename(filename)
        )

        split = SPLIT_BY_VIDEO[source_video]

        image_path = image_index.get(filename)

        if image_path is None:
            print(
                f"[WARNING] Imagem não encontrada: "
                f"{filename}"
            )
            continue

        annotations = annotations_by_image[
            image_id
        ]

        # ----------------------------------------------------
        # Estatísticas da imagem
        # ----------------------------------------------------

        class_counts = Counter()
        size_counts = Counter()

        for annotation in annotations:

            class_name = categories[
                annotation["category_id"]
            ]

            _, _, width, height = (
                annotation["bbox"]
            )

            area = width * height

            size = classify_size(area)

            class_counts[class_name] += 1
            size_counts[size] += 1

        image_rows.append({
            "image_id": image_id,
            "filename": filename,
            "source_video": source_video,
            "split": split,
            "timestamp_video": timestamp_video,

            # OCR entra depois
            "clock_time": None,
            "hour": None,
            "period": None,
            "ocr_success": None,

            "num_annotations": len(annotations),

            "num_gol": class_counts["tail_gol"],
            "num_latam": class_counts["tail_latam"],
            "num_azul": class_counts["tail_azul"],
            "num_other": class_counts["tail_other"],

            "num_small": size_counts["small"],
            "num_medium": size_counts["medium"],
            "num_large": size_counts["large"],
        })

        # ----------------------------------------------------
        # Abre a imagem uma única vez
        # ----------------------------------------------------

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            # ------------------------------------------------
            # Percorre todas as boxes
            # ------------------------------------------------

            for annotation in annotations:

                annotation_id = annotation["id"]

                category_id = annotation[
                    "category_id"
                ]

                class_name = categories[
                    category_id
                ]

                x, y, width, height = (
                    annotation["bbox"]
                )

                area = width * height

                size = classify_size(area)

                center_x = x + width / 2
                center_y = y + height / 2

                center_x_norm = (
                    center_x / image_width
                )

                center_y_norm = (
                    center_y / image_height
                )

                x1, y1, x2, y2 = padded_bbox(
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    image_width=image_width,
                    image_height=image_height,
                )

                crop = image.crop(
                    (x1, y1, x2, y2)
                )

                # --------------------------------------------
                # Pasta compatível com ImageFolder
                # --------------------------------------------

                class_dir = (
                    CROPS_DIR
                    / split
                    / class_name
                )

                class_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                crop_filename = (
                    f"{image_id:04d}_"
                    f"{annotation_id:06d}.jpg"
                )

                crop_path = (
                    class_dir
                    / crop_filename
                )

                crop.save(
                    crop_path,
                    quality=95
                )

                relative_crop_path = (
                    crop_path.relative_to(
                        ROOT_DIR
                    )
                )

                # --------------------------------------------
                # Metadata do crop
                # --------------------------------------------

                crop_rows.append({
                    "annotation_id": annotation_id,
                    "crop_path": str(
                        relative_crop_path
                    ),

                    "image_id": image_id,
                    "filename": filename,

                    "source_video": source_video,
                    "split": split,
                    "timestamp_video": timestamp_video,

                    "category_id": category_id,
                    "class_name": class_name,

                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_width": width,
                    "bbox_height": height,
                    "bbox_area": area,

                    "bbox_aspect_ratio": (
                        width / height
                    ),

                    "center_x": center_x,
                    "center_y": center_y,

                    "center_x_norm": center_x_norm,
                    "center_y_norm": center_y_norm,

                    "size": size,

                    # OCR será preenchido depois
                    "clock_time": None,
                    "hour": None,
                    "period": None,
                })

    # ========================================================
    # SAVE METADATA
    # ========================================================

    images_df = pd.DataFrame(
        image_rows
    )

    crops_df = pd.DataFrame(
        crop_rows
    )

    images_df.to_csv(
        IMAGES_METADATA_PATH,
        index=False
    )

    crops_df.to_csv(
        CROPS_METADATA_PATH,
        index=False
    )

    print()
    print("==============================")
    print("Dataset preparado")
    print("==============================")

    print(
        f"Imagens: {len(images_df)}"
    )

    print(
        f"Crops: {len(crops_df)}"
    )

    print()
    print("Crops por classe:")

    print(
        crops_df[
            "class_name"
        ].value_counts()
    )

    print()
    print("Crops por tamanho:")

    print(
        crops_df[
            "size"
        ].value_counts()
    )

    print()
    print(
        f"Metadata imagens: "
        f"{IMAGES_METADATA_PATH}"
    )

    print(
        f"Metadata crops: "
        f"{CROPS_METADATA_PATH}"
    )


if __name__ == "__main__":
    main()