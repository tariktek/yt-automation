import argparse
import csv
import json
import re
from pathlib import Path


DEFAULT_SOURCE = Path("nvidia-story/arcana-nvidia-gorsel-video-promptlari.txt")
DEFAULT_OUT = Path("visual-pipeline/scenes")


SCENE_RE = re.compile(r"^SCENE\s+(\d+)\s+-\s+(.+)$")


def slugify(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-")[:70] or "scene"


def read_multiline(lines: list[str], start_index: int, stop_markers: tuple[str, ...]) -> tuple[str, int]:
    buffer: list[str] = []
    i = start_index
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith(stop_markers):
            break
        if SCENE_RE.match(stripped) or stripped.startswith("THUMBNAIL ") or stripped.startswith("OPTIONAL "):
            break
        if stripped:
            buffer.append(stripped)
        i += 1
    return " ".join(buffer).strip(), i


def parse_scenes(source: Path) -> list[dict]:
    lines = source.read_text(encoding="utf-8").splitlines()
    scenes: list[dict] = []
    current: dict | None = None
    i = 0

    while i < len(lines):
        stripped = lines[i].strip()
        match = SCENE_RE.match(stripped)

        if match:
            if current:
                scenes.append(current)
            scene_number = int(match.group(1))
            title = match.group(2).strip()
            current = {
                "scene_number": scene_number,
                "scene_id": f"scene_{scene_number:02d}_{slugify(title)}",
                "title": title,
                "timecode": "",
                "narration_cue": "",
                "image_prompt": "",
                "video_prompt": "",
            }
            i += 1
            continue

        if current and stripped.startswith("Timecode:"):
            current["timecode"] = stripped.split(":", 1)[1].strip()
            i += 1
            continue

        if current and stripped.startswith("Narration cue:"):
            current["narration_cue"] = stripped.split(":", 1)[1].strip().strip('"')
            i += 1
            continue

        if current and stripped == "IMAGE PROMPT:":
            prompt, next_i = read_multiline(lines, i + 1, ("VIDEO PROMPT:",))
            current["image_prompt"] = prompt
            i = next_i
            continue

        if current and stripped == "VIDEO PROMPT:":
            prompt, next_i = read_multiline(lines, i + 1, ("SCENE ", "THUMBNAIL ", "OPTIONAL "))
            current["video_prompt"] = prompt
            i = next_i
            continue

        if stripped.startswith("THUMBNAIL PROMPTS"):
            break

        i += 1

    if current:
        scenes.append(current)

    return scenes


def write_outputs(scenes: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = out_dir / "image-prompts"
    video_dir = out_dir / "video-prompts"
    image_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "nvidia-scenes.json"
    json_path.write_text(json.dumps(scenes, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = out_dir / "nvidia-scenes.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scene_number",
                "scene_id",
                "title",
                "timecode",
                "narration_cue",
                "image_prompt",
                "video_prompt",
            ],
        )
        writer.writeheader()
        writer.writerows(scenes)

    for scene in scenes:
        image_path = image_dir / f"{scene['scene_id']}.txt"
        video_path = video_dir / f"{scene['scene_id']}.txt"
        image_path.write_text(scene["image_prompt"] + "\n", encoding="utf-8")
        video_path.write_text(scene["video_prompt"] + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract scene prompts from the Arcana prompt pack.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.source.exists():
        raise SystemExit(f"Source prompt file not found: {args.source}")

    scenes = parse_scenes(args.source)
    if not scenes:
        raise SystemExit("No scenes found. Check the prompt file format.")

    write_outputs(scenes, args.out)
    print(f"Extracted {len(scenes)} scenes to {args.out}")


if __name__ == "__main__":
    main()
