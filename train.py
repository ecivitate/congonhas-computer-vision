import torch
import torch.nn as nn
import time
from pathlib import Path


from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.baseline import BaselineCNN


TRAIN_DIR = (
    "data/dataset_v1/"
    "congonhas2COCO/crops_pad-5/train"
)

VAL_DIR = (
    "data/dataset_v1/"
    "congonhas2COCO/crops_pad-5/val"
)


# ============================================================
# TRANSFORMS
# ============================================================

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


# ============================================================
# DATASETS
# ============================================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=transform,
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=transform,
)

print(train_dataset.class_to_idx)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
)


# ============================================================
# MODEL
# ============================================================

model = BaselineCNN(
    num_classes=4
)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)


# ============================================================
# TRAINING
# ============================================================


for epoch in range(30):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    start_time = time.perf_counter()

    for batch_idx, (images, labels) in enumerate(
        train_loader,
        start=1,
    ):

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels,
        )

        loss.backward()
        optimizer.step()

        # Loss acumulada
        running_loss += loss.item()

        # Accuracy acumulada
        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        # Print a cada 10 batches
        if (
            batch_idx % 10 == 0
            or batch_idx == len(train_loader)
        ):
            current_loss = (
                running_loss / batch_idx
            )

            current_accuracy = (
                correct / total * 100
            )

            print(
                f"Epoch {epoch + 1:02d}/30 | "
                f"Batch {batch_idx:02d}/{len(train_loader)} | "
                f"Loss {current_loss:.4f} | "
                f"Acc {current_accuracy:.2f}%"
            )

    epoch_time = (
        time.perf_counter()
        - start_time
    )

    epoch_loss = (
        running_loss
        / len(train_loader)
    )

    epoch_accuracy = (
        correct
        / total
        * 100
    )

    print(
        f"\nEpoch {epoch + 1:02d} concluída | "
        f"Loss {epoch_loss:.4f} | "
        f"Acc {epoch_accuracy:.2f}% | "
        f"Tempo {epoch_time:.1f}s\n"
    )


MODEL_PATH = Path(
    "experiments/cnn_003_baseline/baseline_model.pt"
)

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

torch.save(
    model.state_dict(),
    MODEL_PATH,
)

print(
    f"Modelo salvo em: {MODEL_PATH}"
)