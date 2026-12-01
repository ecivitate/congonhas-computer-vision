import cv2
from ultralytics import YOLO


model = YOLO(
    "runs/detect/experiments/"
    "yolo_001_baseline3/"
    "weights/best.pt"
)

video_path = "data/raw_videos/video1BQ.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Não foi possível abrir: {video_path}")


class_display = {
    "tail_gol": "GOL",
    "tail_latam": "LATAM",
    "tail_azul": "AZUL",
    "tail_other": "OTHER",
}

frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    if frame_count % 5 != 0:
        continue

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=960,
        conf=0.25,
        verbose=False,
    )
    track_ids = []
    result = results[0]
    if result.boxes.is_track:
        track_ids = result.boxes.id.int().cpu().tolist()

    for box, track_id in zip(result.boxes, track_ids):
        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[class_id]

        label = (
            f"ID {track_id} "
            f"{class_name} "
            f"{confidence:.0%}"
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            1,
        )

        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.imshow("YOLO - video1BQ", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()