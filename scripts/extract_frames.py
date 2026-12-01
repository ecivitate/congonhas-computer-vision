from pathlib import Path
import argparse
import csv
import json
import random
import subprocess


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def run_cmd(cmd: list[str]) -> str:
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return result.stdout


def get_video_duration_seconds(video_path: Path) -> int:
    output = run_cmd([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(video_path),
    ])

    data = json.loads(output)
    return int(float(data["format"]["duration"]))


def seconds_to_label(seconds: int) -> str:
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}h{m:02d}m{s:02d}s"


def extract_frame(video_path: Path, timestamp_seconds: int, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", str(timestamp_seconds),
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", "2",
        "-y",
        str(output_path),
    ]

    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="data/raw_videos")
    parser.add_argument("--output", default="data/frames_to_annotate")
    parser.add_argument("--metadata", default="data/metadata/frames.csv")

    parser.add_argument("--interval-min", type=int, default=30)
    parser.add_argument("--jitter-min", type=int, default=10)
    parser.add_argument("--skip-start-min", type=int, default=2)
    parser.add_argument("--max-frames-per-video", type=int, default=0)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    random.seed(args.seed)

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    metadata_path = Path(args.metadata)

    interval_seconds = args.interval_min * 60
    jitter_seconds = args.jitter_min * 60
    skip_start_seconds = args.skip_start_min * 60

    videos = sorted([
        path for path in input_dir.rglob("*")
        if path.suffix.lower() in VIDEO_EXTENSIONS
    ])

    if not videos:
        raise RuntimeError(f"Nenhum vídeo encontrado em: {input_dir}")

    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for video_path in videos:
        print(f"\nProcessando vídeo: {video_path}")

        duration = get_video_duration_seconds(video_path)
        video_name = video_path.stem

        timestamps = []

        current = skip_start_seconds
        while current < duration - 1:
            jitter = random.randint(-jitter_seconds, jitter_seconds)
            timestamp = current + jitter

            timestamp = max(skip_start_seconds, timestamp)
            timestamp = min(duration - 1, timestamp)

            timestamps.append(timestamp)
            current += interval_seconds

        if args.max_frames_per_video > 0:
            timestamps = timestamps[:args.max_frames_per_video]

        for timestamp in timestamps:
            timestamp_label = seconds_to_label(timestamp)

            output_name = f"{video_name}__{timestamp_label}.jpg"
            output_path = output_dir / video_name / output_name

            if output_path.exists():
                print(f"  Já existe: {output_path}")
                continue

            try:
                extract_frame(video_path, timestamp, output_path)

                rows.append({
                    "video": str(video_path),
                    "frame": str(output_path),
                    "timestamp_seconds": timestamp,
                    "timestamp_label": timestamp_label,
                })

                print(f"  Frame salvo: {output_path}")

            except subprocess.CalledProcessError:
                print(f"  Erro ao extrair {timestamp_label} de {video_path}")

    with metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video",
                "frame",
                "timestamp_seconds",
                "timestamp_label",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nFinalizado.")
    print(f"CSV salvo em: {metadata_path}")


if __name__ == "__main__":
    main()