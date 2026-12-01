import random

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import datasets, transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from models.baseline import BaselineCNN


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = (
    "experiments/cnn_003_baseline/"
    "baseline_model.pt"
)

TEST_DIR = (
    "data/dataset_v1/congonhas2COCO/"
    "crops_pad-5/test"
)

IMAGE_SIZE = 128

# Quantos exemplos queremos por classe
NUM_CORRECT_PER_CLASS = 2
NUM_ERRORS_PER_CLASS = 2

SEED = 42


# ============================================================
# REPRODUTIBILIDADE
# ============================================================

random.seed(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


# ============================================================
# DATASET
# ============================================================

dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform,
)

print("Classes:", dataset.class_to_idx)

idx_to_class = {
    index: name
    for name, index in dataset.class_to_idx.items()
}


# ============================================================
# MODELO
# ============================================================

model = BaselineCNN(
    num_classes=len(dataset.classes)
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True,
)

model.load_state_dict(state_dict)

model.to(device)
model.eval()


# ============================================================
# COLETA TODAS AS PREDIÇÕES
# ============================================================

examples = []

print()
print("Analisando imagens...")


for index in range(len(dataset)):

    input_tensor, true_class = dataset[index]

    image_path = dataset.samples[index][0]

    input_batch = (
        input_tensor
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():

        output = model(input_batch)

        probabilities = torch.softmax(
            output,
            dim=1,
        )

        predicted_class = (
            probabilities
            .argmax(dim=1)
            .item()
        )

        confidence = probabilities[
            0,
            predicted_class
        ].item()

    correct = (
        predicted_class == true_class
    )

    examples.append({
        "path": image_path,
        "true": true_class,
        "pred": predicted_class,
        "confidence": confidence,
        "correct": correct,
    })


# ============================================================
# ORGANIZA POR CLASSE
# ============================================================

selected_examples = {}


for class_id in range(len(dataset.classes)):

    correct_examples = [
        example
        for example in examples
        if (
            example["true"] == class_id
            and example["correct"]
        )
    ]

    error_examples = [
        example
        for example in examples
        if (
            example["true"] == class_id
            and not example["correct"]
        )
    ]

    random.shuffle(correct_examples)
    random.shuffle(error_examples)

    selected_examples[class_id] = {
        "correct": (
            correct_examples[
                :NUM_CORRECT_PER_CLASS
            ]
        ),
        "errors": (
            error_examples[
                :NUM_ERRORS_PER_CLASS
            ]
        ),
    }


# ============================================================
# GRAD-CAM
# ============================================================

# última camada convolucional
target_layers = [
    model.features[6]
]

cam = GradCAM(
    model=model,
    target_layers=target_layers,
)


def create_gradcam(example):

    image = (
        Image
        .open(example["path"])
        .convert("RGB")
    )

    resized_image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    input_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(device)
    )

    # Queremos explicar a decisão tomada pela CNN
    target_class = example["pred"]

    targets = [
        ClassifierOutputTarget(
            target_class
        )
    ]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets,
    )[0]

    rgb_image = (
        np.array(resized_image)
        .astype(np.float32)
        / 255.0
    )

    visualization = show_cam_on_image(
        rgb_image,
        grayscale_cam,
        use_rgb=True,
    )

    return visualization


# ============================================================
# MONTA LISTA FINAL PARA EXIBIÇÃO
# ============================================================

rows = []

for class_id in range(len(dataset.classes)):

    row = []

    row.extend(
        selected_examples[class_id]["correct"]
    )

    row.extend(
        selected_examples[class_id]["errors"]
    )

    rows.append(row)


num_rows = len(dataset.classes)

num_cols = (
    NUM_CORRECT_PER_CLASS
    + NUM_ERRORS_PER_CLASS
)


# ============================================================
# CRIA JANELA
# ============================================================

fig, axes = plt.subplots(
    num_rows,
    num_cols,
    figsize=(
        4 * num_cols,
        4 * num_rows,
    ),
)

fig.suptitle(
    "Baseline CNN - Grad-CAM",
    fontsize=16,
)


# ============================================================
# PREENCHE GRID
# ============================================================

for row_index, class_id in enumerate(
    range(len(dataset.classes))
):

    class_name = idx_to_class[class_id]

    row_examples = rows[row_index]

    for col_index in range(num_cols):

        ax = axes[
            row_index,
            col_index
        ]

        # Pode acontecer de uma classe não possuir
        # erros suficientes
        if col_index >= len(row_examples):

            ax.axis("off")
            continue

        example = row_examples[col_index]

        visualization = create_gradcam(
            example
        )

        ax.imshow(
            visualization
        )

        true_name = idx_to_class[
            example["true"]
        ]

        pred_name = idx_to_class[
            example["pred"]
        ]

        confidence = (
            example["confidence"]
        )

        if example["correct"]:
            status = "ACERTO"
        else:
            status = "ERRO"

        title = (
            f"{status}\n"
            f"Real: {true_name}\n"
            f"Pred: {pred_name}\n"
            f"Conf: {confidence:.1%}"
        )

        ax.set_title(
            title,
            fontsize=9,
        )

        ax.axis("off")


# ============================================================
# NOMES DAS LINHAS
# ============================================================

for row_index, class_id in enumerate(
    range(len(dataset.classes))
):

    class_name = idx_to_class[class_id]

    axes[row_index, 0].set_ylabel(
        class_name,
        fontsize=12,
    )


# ============================================================
# TÍTULOS DAS COLUNAS
# ============================================================

column_names = []

for i in range(
    NUM_CORRECT_PER_CLASS
):
    column_names.append(
        f"Acerto {i + 1}"
    )

for i in range(
    NUM_ERRORS_PER_CLASS
):
    column_names.append(
        f"Erro {i + 1}"
    )


for col_index, name in enumerate(
    column_names
):

    axes[0, col_index].text(
        0.5,
        1.32,
        name,
        transform=axes[
            0,
            col_index
        ].transAxes,
        ha="center",
        fontsize=11,
        fontweight="bold",
    )


# ============================================================
# FINALIZA
# ============================================================

plt.tight_layout()

plt.subplots_adjust(
    top=0.90
)

OUTPUT_PATH = "gradcam_grid.png"

plt.savefig(
    OUTPUT_PATH,
    dpi=150,
    bbox_inches="tight",
)

print()
print(
    f"Resultado salvo em: "
    f"{OUTPUT_PATH}"
)

plt.show()