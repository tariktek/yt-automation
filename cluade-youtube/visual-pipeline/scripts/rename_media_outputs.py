import argparse
import json
import re
import shutil
from pathlib import Path

from media_naming import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    image_prompt_filename,
    image_stem,
    output_with_collision_suffix,
    video_filename,
    video_prompt_filename,
)


DEFAULT_SCENES = Path("visual-pipeline/scenes/nvidia-scenes.json")
DEFAULT_IMAGES = Path("visual-pipeline/outputs/fal-images")
DEFAULT_VIDEOS = Path("visual-pipeline/outputs/fal-videos")
NUMBER_RE = re.compile(r"^(\d{2})_")
SCENE_DIR_RE = re.compile(r"^scene_(\d{2})_")
ATTEMPT_RE = re.compile(r"_attempt_(\d{2})_(\d{2})$", re.IGNORECASE)


def load_scenes(path: Path) -> dict[int, dict]:
    if not path.exists():
        raise SystemExit(f"Scene manifest not found: {path}")
    scenes = json.loads(path.read_text(encoding="utf-8"))
    return {scene["scene_number"]: scene for scene in scenes}


def scene_number_from_path(path: Path) -> int | None:
    match = NUMBER_RE.match(path.name)
    if not match:
        return None
    return int(match.group(1))


def rename_file(source: Path, target: Path, dry_run: bool) -> bool:
    if source.resolve() == target.resolve():
        return False
    final_target = output_with_collision_suffix(target)
    print(f"{'Would move' if dry_run else 'Moved'} {source} -> {final_target}")
    if not dry_run:
        final_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(final_target))
    return True


def rename_images(scenes_by_number: dict[int, dict], image_dir: Path, dry_run: bool) -> int:
    if not image_dir.exists():
        return 0

    moved = 0
    for path in sorted(image_dir.iterdir()):
        if not path.is_file():
            continue
        scene_number = scene_number_from_path(path)
        if scene_number is None or scene_number not in scenes_by_number:
            continue

        scene = scenes_by_number[scene_number]
        if path.suffix.lower() == ".json" and path.name.endswith("_prompt.json"):
            target = image_dir / image_prompt_filename(scene)
            moved += int(rename_file(path, target, dry_run))
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        attempt_match = ATTEMPT_RE.search(path.stem)
        attempt = int(attempt_match.group(1)) if attempt_match else 1
        index = int(attempt_match.group(2)) if attempt_match else 1
        target = image_dir / f"{image_stem(scene, attempt, index)}{path.suffix.lower()}"
        moved += int(rename_file(path, target, dry_run))
    return moved


def scene_number_from_scene_dir(path: Path) -> int | None:
    match = SCENE_DIR_RE.match(path.name)
    if not match:
        return None
    return int(match.group(1))


def flatten_nested_videos(video_dir: Path, scenes_by_number: dict[int, dict], dry_run: bool) -> int:
    if not video_dir.exists():
        return 0

    moved = 0
    for scene_dir in sorted(video_dir.iterdir()):
        if not scene_dir.is_dir():
            continue
        scene_number = scene_number_from_scene_dir(scene_dir)
        if scene_number is None or scene_number not in scenes_by_number:
            continue
        scene = scenes_by_number[scene_number]

        for path in sorted(scene_dir.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() == ".json":
                target = video_dir / video_prompt_filename(scene)
            elif path.suffix.lower() in VIDEO_EXTENSIONS:
                target = video_dir / video_filename(scene, extension=path.suffix.lower())
            else:
                continue
            moved += int(rename_file(path, target, dry_run))
    return moved


def rename_videos(scenes_by_number: dict[int, dict], video_dir: Path, dry_run: bool) -> int:
    if not video_dir.exists():
        return 0

    moved = flatten_nested_videos(video_dir, scenes_by_number, dry_run)
    for path in sorted(video_dir.iterdir()):
        if not path.is_file():
            continue
        scene_number = scene_number_from_path(path)
        if scene_number is None or scene_number not in scenes_by_number:
            continue

        scene = scenes_by_number[scene_number]
        if path.suffix.lower() == ".json" and path.name.endswith("_prompt.json"):
            target = video_dir / video_prompt_filename(scene)
            moved += int(rename_file(path, target, dry_run))
            continue

        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        target = video_dir / video_filename(scene, extension=path.suffix.lower())
        moved += int(rename_file(path, target, dry_run))
    return moved


def main() -> None:
    parser = argparse.ArgumentParser(description="Rename generated image/video outputs to transcript-based filenames.")
    parser.add_argument("--scenes", type=Path, default=DEFAULT_SCENES)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenes_by_number = load_scenes(args.scenes)
    image_count = rename_images(scenes_by_number, args.images, args.dry_run)
    video_count = rename_videos(scenes_by_number, args.videos, args.dry_run)
    print(f"Done. Renamed {image_count} image file(s) and {video_count} video file(s).")


if __name__ == "__main__":
    main()
