import re
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}


def slugify(value: str, max_length: int = 90) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    if not value:
        value = "scene"
    return value[:max_length].strip("-") or "scene"


def scene_transcript_slug(scene: dict, max_length: int = 90) -> str:
    source = scene.get("narration_cue") or scene.get("title") or scene.get("scene_id") or "scene"
    return slugify(source, max_length=max_length)


def scene_prefix(scene: dict) -> str:
    return f"{scene['scene_number']:02d}_{scene_transcript_slug(scene)}"


def image_stem(scene: dict, attempt: int, index: int) -> str:
    return f"{scene_prefix(scene)}_attempt_{attempt:02d}_{index:02d}"


def image_prompt_filename(scene: dict) -> str:
    return f"{scene_prefix(scene)}_prompt.json"


def video_filename(scene: dict, extension: str = ".mp4") -> str:
    return f"{scene_prefix(scene)}{extension}"


def video_prompt_filename(scene: dict) -> str:
    return f"{scene_prefix(scene)}_prompt.json"


def output_with_collision_suffix(path: Path) -> Path:
    if not path.exists():
        return path

    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{index:02d}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1
