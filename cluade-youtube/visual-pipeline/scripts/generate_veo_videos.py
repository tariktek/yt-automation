import argparse
import json
import time
from pathlib import Path

from env_utils import get_gemini_api_key
from media_naming import VIDEO_EXTENSIONS, video_filename, video_prompt_filename


DEFAULT_SCENES = Path("visual-pipeline/scenes/nvidia-scenes.json")
DEFAULT_OUT = Path("visual-pipeline/outputs/veo-videos")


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


def existing_video(out_dir: Path, scene: dict) -> Path | None:
    expected_prefix = video_filename(scene, extension="").lower()
    for path in sorted(out_dir.glob(f"{scene['scene_number']:02d}_*")):
        if path.suffix.lower() in VIDEO_EXTENSIONS and path.stem.lower().startswith(expected_prefix):
            return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate selected scene videos with Google Veo.")
    parser.add_argument("--scenes", type=Path, default=DEFAULT_SCENES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default="veo-3.1-generate-preview")
    parser.add_argument("--aspect-ratio", default="16:9", choices=["16:9", "9:16"])
    parser.add_argument("--duration-seconds", type=int, default=8)
    parser.add_argument("--resolution", default="720p", choices=["720p", "1080p"])
    parser.add_argument("--generate-audio", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--scene", type=int, action="append", default=[])
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--poll-seconds", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenes = selected_scenes(load_scenes(args.scenes), args.scene, args.start, args.end)
    if not scenes:
        raise SystemExit("No scenes selected.")

    args.out.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for scene in scenes:
            print(f"[dry-run] {video_filename(scene)} | {args.model}: {scene['video_prompt'][:120]}...")
        return

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise SystemExit("Missing dependency. Run: python -m pip install -r visual-pipeline/requirements.txt") from exc

    client = genai.Client(api_key=get_gemini_api_key())

    for scene in scenes:
        existing = existing_video(args.out, scene)
        if existing and not args.overwrite:
            print(f"Skipping {scene['scene_id']}: existing video found at {existing}")
            continue

        prompt_path = args.out / video_prompt_filename(scene)
        prompt_path.write_text(json.dumps(scene, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"Submitting {scene['scene_id']} to {args.model}")
        operation = client.models.generate_videos(
            model=args.model,
            prompt=scene["video_prompt"],
            config=types.GenerateVideosConfig(
                number_of_videos=1,
                aspect_ratio=args.aspect_ratio,
                duration_seconds=args.duration_seconds,
                resolution=args.resolution,
                generate_audio=args.generate_audio,
                person_generation="allow_adult",
            ),
        )

        while not operation.done:
            print(f"Waiting for {scene['scene_id']}...")
            time.sleep(args.poll_seconds)
            operation = client.operations.get(operation)

        generated_video = operation.response.generated_videos[0]
        client.files.download(file=generated_video.video)
        out_path = args.out / video_filename(scene)
        generated_video.video.save(str(out_path))
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
