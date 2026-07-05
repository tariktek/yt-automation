import argparse
import json
import time
from pathlib import Path

from env_utils import get_gemini_api_key
from media_naming import IMAGE_EXTENSIONS, image_prompt_filename, image_stem


DEFAULT_SCENES = Path("visual-pipeline/scenes/nvidia-scenes.json")
DEFAULT_OUT = Path("visual-pipeline/outputs/gemini-images")
DEFAULT_MODEL = "imagen-4.0-fast-generate-001"


def is_quota_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "429" in text or "resource_exhausted" in text or "quota" in text or "rate limit" in text


def load_scenes(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Scene manifest not found: {path}. Run extract_scene_prompts.py first.")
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


def is_imagen_model(model: str) -> bool:
    return model.startswith("imagen-")


def extension_from_mime(mime_type: str | None) -> str:
    mime = (mime_type or "").lower()
    if mime == "image/jpeg":
        return ".jpg"
    if mime == "image/webp":
        return ".webp"
    return ".png"


def extension_from_image_bytes(image_bytes: bytes | None, mime_type: str | None) -> str:
    if image_bytes:
        if image_bytes.startswith(b"\xff\xd8"):
            return ".jpg"
        if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
            return ".webp"
        if image_bytes.startswith(b"\x89PNG"):
            return ".png"
    return extension_from_mime(mime_type)


def existing_attempt_images(out_dir: Path, scene: dict, attempt: int) -> list[Path]:
    pattern = f"{scene['scene_number']:02d}_*_attempt_{attempt:02d}_*.*"
    return sorted(path for path in out_dir.glob(pattern) if path.suffix.lower() in IMAGE_EXTENSIONS)


def save_gemini_native_images(response, scene: dict, attempt: int, out_dir: Path) -> int:
    saved = 0
    for index, part in enumerate(response.parts or []):
        inline_data = getattr(part, "inline_data", None)
        if inline_data is None:
            if getattr(part, "text", None):
                print(f"{scene['scene_id']} text response: {part.text[:200]}")
            continue
        image = part.as_image()
        image_path = out_dir / f"{image_stem(scene, attempt, index + 1)}{extension_from_mime(inline_data.mime_type)}"
        image.save(image_path)
        saved += 1
        print(f"Saved {image_path}")
    return saved


def save_imagen_images(response, scene: dict, attempt: int, out_dir: Path) -> int:
    saved = 0
    for index, generated_image in enumerate(response.generated_images or []):
        reason = getattr(generated_image, "rai_filtered_reason", None)
        if reason:
            print(f"{scene['scene_id']} RAI filter reason: {reason}")

        image = getattr(generated_image, "image", None)
        if image is None:
            continue

        image_bytes = getattr(image, "image_bytes", None)
        mime_type = getattr(image, "mime_type", None)
        image_path = out_dir / f"{image_stem(scene, attempt, index + 1)}{extension_from_image_bytes(image_bytes, mime_type)}"
        image.save(str(image_path))
        saved += 1
        print(f"Saved {image_path}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scene stills with Google Imagen or Gemini image models.")
    parser.add_argument("--scenes", type=Path, default=DEFAULT_SCENES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aspect-ratio", default="16:9", choices=["1:1", "3:4", "4:3", "9:16", "16:9"])
    parser.add_argument("--image-size", choices=["1K", "2K"], help="Imagen Standard/Ultra only. Fast supports 1K output.")
    parser.add_argument("--person-generation", default="allow_adult", choices=["dont_allow", "allow_adult", "allow_all"])
    parser.add_argument("--output-mime-type", choices=["image/png", "image/jpeg", "image/webp"])
    parser.add_argument("--scene", type=int, action="append", default=[])
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--copies", type=int, default=1, help="Generate this many attempts per scene.")
    parser.add_argument("--sleep", type=float, default=15.0, help="Seconds to wait between generation calls.")
    parser.add_argument("--retry-count", type=int, default=2)
    parser.add_argument("--retry-wait", type=float, default=60.0, help="Seconds to wait before retrying a failed call.")
    parser.add_argument("--continue-on-quota", action="store_true", help="Keep going after quota/rate-limit errors.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing attempt files.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenes = selected_scenes(load_scenes(args.scenes), args.scene, args.start, args.end)
    if not scenes:
        raise SystemExit("No scenes selected.")

    args.out.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for scene in scenes:
            route = "Imagen generate_images" if is_imagen_model(args.model) else "Gemini generate_content"
            print(f"[dry-run] {route} | {args.model} | {scene['scene_id']}: {scene['image_prompt'][:120]}...")
        return

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise SystemExit("Missing dependency. Run: python -m pip install -r visual-pipeline/requirements.txt") from exc

    client = genai.Client(api_key=get_gemini_api_key())
    use_imagen = is_imagen_model(args.model)
    route_name = "Imagen generate_images" if use_imagen else "Gemini generate_content"
    print(f"Using {route_name} with model {args.model}")
    had_failure = False

    for scene in scenes:
        meta_path = args.out / image_prompt_filename(scene)
        meta_path.write_text(json.dumps(scene, indent=2, ensure_ascii=False), encoding="utf-8")

        for attempt in range(1, args.copies + 1):
            existing = existing_attempt_images(args.out, scene, attempt)
            if existing and not args.overwrite:
                print(f"Skipping {scene['scene_id']} attempt {attempt}: existing image found.")
                continue

            response = None
            for retry_index in range(args.retry_count + 1):
                try:
                    if use_imagen:
                        config_kwargs = {
                            "number_of_images": 1,
                            "aspect_ratio": args.aspect_ratio,
                            "person_generation": args.person_generation,
                            "include_rai_reason": True,
                        }
                        if args.image_size:
                            config_kwargs["image_size"] = args.image_size
                        if args.output_mime_type:
                            config_kwargs["output_mime_type"] = args.output_mime_type
                        response = client.models.generate_images(
                            model=args.model,
                            prompt=scene["image_prompt"],
                            config=types.GenerateImagesConfig(**config_kwargs),
                        )
                    else:
                        response = client.models.generate_content(
                            model=args.model,
                            contents=[scene["image_prompt"]],
                        )
                    break
                except Exception as exc:
                    had_failure = True
                    quota_error = is_quota_error(exc)
                    print(
                        f"Generation failed for {scene['scene_id']} attempt {attempt} "
                        f"try {retry_index + 1}/{args.retry_count + 1}: {type(exc).__name__}: {exc}"
                    )
                    if quota_error and not args.continue_on_quota:
                        print("Quota/rate-limit error detected. Stopping to avoid burning requests.")
                        raise SystemExit(2)
                    if retry_index < args.retry_count:
                        print(f"Waiting {args.retry_wait} seconds before retry...")
                        time.sleep(args.retry_wait)

            if response is None:
                continue

            if use_imagen:
                saved = save_imagen_images(response, scene, attempt, args.out)
            else:
                saved = save_gemini_native_images(response, scene, attempt, args.out)

            if not saved:
                print(f"No image returned for {scene['scene_id']} attempt {attempt}. Check safety filters or model access.")

            time.sleep(args.sleep)

    if had_failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
