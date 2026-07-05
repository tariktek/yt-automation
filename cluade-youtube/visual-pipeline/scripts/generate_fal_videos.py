import argparse
import json
import time
from pathlib import Path

import requests

from env_utils import get_fal_api_key
from media_naming import VIDEO_EXTENSIONS, video_filename, video_prompt_filename


DEFAULT_SCENES = Path("visual-pipeline/scenes/nvidia-scenes.json")
DEFAULT_OUT = Path("visual-pipeline/outputs/fal-videos")
DEFAULT_MODEL = "fal-ai/wan-25-preview/text-to-video"
WAN_TEXT_TO_VIDEO_MODEL = "fal-ai/wan-25-preview/text-to-video"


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


def existing_video(out_dir: Path, scene: dict) -> Path | None:
    expected_prefix = video_filename(scene, extension="").lower()
    for path in sorted(out_dir.glob(f"{scene['scene_number']:02d}_*")):
        if path.suffix.lower() in VIDEO_EXTENSIONS and path.stem.lower().startswith(expected_prefix):
            return path
    return None


def download_file(url: str, target: Path) -> None:
    response = requests.get(url, timeout=600)
    response.raise_for_status()
    target.write_bytes(response.content)


def truncate_words(value: str, max_chars: int) -> str:
    value = " ".join(value.split())
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:") + "."


def normalize_wan_duration(duration_seconds: int) -> str:
    return "5" if duration_seconds <= 7 else "10"


def fal_video_arguments(model: str, scene: dict, args: argparse.Namespace) -> dict:
    if model == WAN_TEXT_TO_VIDEO_MODEL:
        aspect_ratio = args.aspect_ratio if args.aspect_ratio in {"16:9", "9:16", "1:1"} else "16:9"
        resolution = args.resolution if args.resolution in {"480p", "720p", "1080p"} else "480p"
        return {
            "prompt": truncate_words(scene["video_prompt"], 1600),
            "resolution": resolution,
            "duration": normalize_wan_duration(args.duration_seconds),
            "aspect_ratio": aspect_ratio,
            "negative_prompt": "low resolution, error, worst quality, low quality, defects, jitter, distorted motion",
            "enable_prompt_expansion": True,
            "enable_safety_checker": True,
        }

    return {
        "prompt": scene["video_prompt"],
        "resolution": args.resolution,
        "duration": str(args.duration_seconds),
        "aspect_ratio": args.aspect_ratio,
        "generate_audio": bool(args.generate_audio),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate selected scene videos with fal.ai.")
    parser.add_argument("--scenes", type=Path, default=DEFAULT_SCENES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--aspect-ratio", default="16:9", choices=["auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"])
    parser.add_argument("--duration-seconds", type=int, default=5)
    parser.add_argument("--resolution", default="480p", choices=["480p", "720p", "1080p"])
    parser.add_argument("--generate-audio", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--scene", type=int, action="append", default=[])
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--poll-seconds", type=int, default=10, help="Accepted for UI compatibility.")
    parser.add_argument("--sleep", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenes = selected_scenes(load_scenes(args.scenes), args.scene, args.start, args.end)
    if not scenes:
        raise SystemExit("No scenes selected.")

    args.out.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for scene in scenes:
            print(f"[dry-run] fal video | {args.model} | {video_filename(scene)}: {scene['video_prompt'][:120]}...")
        return

    get_fal_api_key()
    try:
        import fal_client
    except ImportError as exc:
        raise SystemExit("Missing fal-client. Run: python -m pip install -r visual-pipeline/requirements.txt") from exc

    for scene in scenes:
        existing = existing_video(args.out, scene)
        if existing and not args.overwrite:
            print(f"Skipping {scene['scene_id']}: existing video found at {existing}")
            continue

        prompt_path = args.out / video_prompt_filename(scene)
        prompt_path.write_text(json.dumps(scene, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"Submitting {scene['scene_id']} to {args.model}")
        result = fal_client.subscribe(
            args.model,
            arguments=fal_video_arguments(args.model, scene, args),
            with_logs=True,
            on_queue_update=lambda update: [
                print(log["message"]) for log in update.logs
            ]
            if hasattr(update, "logs") and update.logs
            else None,
        )

        video = result.get("video", {})
        video_url = video.get("url")
        if not video_url:
            print(f"No video returned for {scene['scene_id']}.")
            continue
        out_path = args.out / video_filename(scene)
        download_file(video_url, out_path)
        print(f"Saved {out_path}")
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
