from pathlib import Path
import cv2


CLOCK_ROI = {
    "x1": 27,
    "y1": 664,
    "x2": 107,
    "y2": 694,
}


def crop_clock(image):
    x1 = CLOCK_ROI["x1"]
    y1 = CLOCK_ROI["y1"]
    x2 = CLOCK_ROI["x2"]
    y2 = CLOCK_ROI["y2"]

    return image[y1:y2, x1:x2]


def preprocess_debug(crop):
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

    equalized = cv2.equalizeHist(gray)

    _, binary = cv2.threshold(
        equalized,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    _, binary_inv = cv2.threshold(
        equalized,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    cv2.imwrite("debug_01_crop.jpg", crop)
    cv2.imwrite("debug_02_resized.jpg", resized)
    cv2.imwrite("debug_03_gray.jpg", gray)
    cv2.imwrite("debug_04_equalized.jpg", equalized)
    cv2.imwrite("debug_05_binary.jpg", binary)
    cv2.imwrite("debug_06_binary_inv.jpg", binary_inv)

    return binary


if __name__ == "__main__":
    image_path = Path(
        "data/dataset_v1/congonhas2COCO/images/Train/"
        "video1BQ__00h02m00s.jpg"
    )

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Não foi possível abrir a imagem: {image_path}"
        )

    crop = crop_clock(image)

    preprocess_debug(crop)

    print("Imagens de debug geradas.")