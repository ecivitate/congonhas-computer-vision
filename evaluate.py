import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.baseline import BaselineCNN

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt
import csv


TEST_DIR = (
    "data/dataset_v1/"
    "congonhas2COCO/crops_pad-5/test"
)

MODEL_PATH = (
    "experiments/"
    "cnn_003_baseline/"
    "baseline_model.pt"
)


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


# ============================================================
# DATASET
# ============================================================

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
)

print(
    "Classes:",
    test_dataset.class_to_idx,
)


# ============================================================
# MODEL
# ============================================================

model = BaselineCNN(
    num_classes=4
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        weights_only=True,
    )
)

model.eval()


# ============================================================
# TEST
# ============================================================

correct = 0
total = 0

all_labels = []
all_predictions = []
all_confidences = []
all_paths = [
    path
    for path, _ in test_dataset.samples
]

with torch.inference_mode():

    for images, labels in test_loader:

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidences, predictions = (
            probabilities.max(dim=1)
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        all_labels.extend(
            labels.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_confidences.extend(
            confidences.cpu().tolist()
        )

accuracy = correct / total * 100


print()
print(
    f"Test accuracy: "
    f"{accuracy:.2f}%"
)

print(
    f"Acertos: "
    f"{correct}/{total}"
)

class_names = test_dataset.classes

print()
print("ERROS:")
print("=" * 80)

for path, true_idx, pred_idx, confidence in zip(
    all_paths,
    all_labels,
    all_predictions,
    all_confidences,
):
    if true_idx != pred_idx:

        print(
            f"\nImagem: {path}\n"
            f"Real: {class_names[true_idx]}\n"
            f"Predito: {class_names[pred_idx]}\n"
            f"Confiança: {confidence * 100:.2f}%"
        )

with open(
    "experiments/cnn_003_baseline/test_predictions.csv",
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "crop_path",
        "true_class",
        "predicted_class",
        "confidence",
        "correct",
    ])

    for path, true_idx, pred_idx, confidence in zip(
        all_paths,
        all_labels,
        all_predictions,
        all_confidences,
    ):

        writer.writerow([
            path,
            class_names[true_idx],
            class_names[pred_idx],
            confidence,
            true_idx == pred_idx,
        ])

cm = confusion_matrix(
    all_labels,
    all_predictions,
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names,
)

display.plot()

plt.title(
    "Baseline CNN - Confusion Matrix"
)

plt.tight_layout()
plt.show()