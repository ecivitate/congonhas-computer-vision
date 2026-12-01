from ultralytics import YOLO


DATA_YAML = (
    "data/dataset_v1/"
    "congonhas2YOLO/data.yaml"
)


def main():

    # Modelo pré-treinado
    model = YOLO("yolo26s.pt")

    model.train(
        data=DATA_YAML,

        epochs=50,
        imgsz=960,
        batch=8,

        project="experiments",
        name="yolo_001_baseline",
    )


if __name__ == "__main__":
    main()