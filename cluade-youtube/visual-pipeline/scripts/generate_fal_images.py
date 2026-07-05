import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from env_utils import get_fal_api_key
from media_naming import IMAGE_EXTENSIONS, image_prompt_filename, image_stem


DEFAULT_SCENES = Path("visual-pipeline/scenes/nvidia-scenes.json")
DEFAULT_OUT = Path("visual-pipeline/outputs/fal-images")
DEFAULT_MODEL = "fal-ai/flux/schnell"
ASPECT_IMAGE_SIZES = {
    "16:9": "landscape_16_9",
    "9:16": "portrait_16_9",
    "1:1": "square",
    "4:3": "landscape_4_3",
    "3:4": "portrait_4_3",
}


def load_scenes(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Scene manifest not found: {path}. Generate scene prompts first.")
    return json.loads(path.read_text(encoding="utf-8"))


def selected_scenes(scenes: list[dict], scene: list[int], start: int | None, end: int | None) -> list[dict]:
    if scene:
        wanted = set(scene)
        return [item for item in scenes if item["scene_number"] in wanted]
    if start is not None or end is not None:
        start = start or 1
        end = end or 9999
        return [item for item in scenes if start <= item["scene_number"] <= end]
    return scenes


def image_size_from_aspect(aspect_ratio: str) -> str:
    return ASPECT_IMAGE_SIZES.get(aspect_ratio, "landscape_16_9")


def prompt_for_aspect(prompt: str, aspect_ratio: str) -> str:
    if aspect_ratio not in {"16:9", "9:16"}:
        return prompt

    conflicting_ratio = "9:16" if aspect_ratio == "16:9" else "16:9"
    return re.sub(re.escape(conflicting_ratio), aspect_ratio, prompt, flags=re.IGNORECASE)


def fal_image_arguments(model: str, prompt: str, aspect_ratio: str) -> dict:
    arguments = {
        "prompt": prompt_for_aspect(prompt, aspect_ratio),
        "image_size": image_size_from_aspect(aspect_ratio),
        "num_images": 1,
        "output_format": "png",
    }
    if model == "fal-ai/flux/schnell":
        arguments["num_inference_steps"] = 4
    return arguments


def extension_from_result(image: dict) -> str:
    content_type = (image.get("content_type") or "").lower()
    if "jpeg" in content_type or "jpg" in content_type:
        return ".jpg"
    if "webp" in content_type:
        return ".webp"
    if "png" in content_type:
        return ".png"

    path = urlparse(image.get("url", "")).path.lower()
    for suffix in IMAGE_EXTENSIONS:
        if path.endswith(suffix):
            return suffix
    return ".png"


def existing_attempt_images(out_dir: Path, scene: dict, attempt: int) -> list[Path]:
    pattern = f"{scene['scene_number']:02d}_*_attempt_{attempt:02d}_*.*"
    return sorted(path for path in out_dir.glob(pattern) if path.suffix.lower() in IMAGE_EXTENSIONS)


def download_file(url: str, target: Path) -> None:
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    target.write_bytes(response.content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scene stills with fal.ai image models.")
    parser.add_argument("--scenes", type=Path, default=DEFAULT_SCENES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aspect-ratio", default="16:9", choices=["1:1", "3:4", "4:3", "9:16", "16:9"])
    parser.add_argument("--scene", type=int, action="append", default=[])
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--sleep", type=float, default=15.0)
    parser.add_argument("--retry-count", type=int, default=2)
    parser.add_argument("--retry-wait", type=float, default=60.0)
    parser.add_argument("--continue-on-quota", action="store_true", help="Accepted for UI compatibility.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenes = selected_scenes(load_scenes(args.scenes), args.scene, args.start, args.end)
    if not scenes:
        raise SystemExit("No scenes selected.")

    args.out.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        request_preview = fal_image_arguments(args.model, "", args.aspect_ratio)
        for scene in scenes:
            print(
                f"[dry-run] fal image | {args.model} | "
                f"image_size={request_preview['image_size']} | "
                f"{image_stem(scene, 1, 1)}: "
                f"{prompt_for_aspect(scene['image_prompt'], args.aspect_ratio)[:120]}..."
            )
        return

    get_fal_api_key()
    try:
        import fal_client
    except ImportError as exc:
        raise SystemExit("Missing fal-client. Run: python -m pip install -r visual-pipeline/requirements.txt") from exc

    for scene in scenes:
        meta_path = args.out / image_prompt_filename(scene)
        meta_path.write_text(json.dumps(scene, indent=2, ensure_ascii=False), encoding="utf-8")

        for attempt in range(1, args.copies + 1):
            existing = existing_attempt_images(args.out, scene, attempt)
            if existing and not args.overwrite:
                print(f"Skipping {scene['scene_id']} attempt {attempt}: existing image found.")
                continue

            result = None
            for retry_index in range(args.retry_count + 1):
                try:
                    result = fal_client.subscribe(
                        args.model,
                        arguments=fal_image_arguments(args.model, scene["image_prompt"], args.aspect_ratio),
                    )
                    break
                except Exception as exc:
                    print(
                        f"fal image generation failed for {scene['scene_id']} attempt {attempt} "
                        f"try {retry_index + 1}/{args.retry_count + 1}: {type(exc).__name__}: {exc}"
                    )
                    if retry_index < args.retry_count:
                        time.sleep(args.retry_wait)

            if not result:
                continue

            saved = 0
            for index, image in enumerate(result.get("images", []), start=1):
                image_url = image.get("url")
                if not image_url:
                    continue
                image_path = args.out / f"{image_stem(scene, attempt, index)}{extension_from_result(image)}"
                download_file(image_url, image_path)
                saved += 1
                print(f"Saved {image_path}")

            if not saved:
                print(f"No image returned for {scene['scene_id']} attempt {attempt}.")

            time.sleep(args.sleep)


if __name__ == "__main__":
    main()
