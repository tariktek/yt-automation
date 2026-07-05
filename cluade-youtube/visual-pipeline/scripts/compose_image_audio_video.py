import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from media_naming import IMAGE_EXTENSIONS, scene_prefix


APP_DIR = Path(__file__).resolve().parents[1]
VENDOR_DIR = APP_DIR / ".vendor"
PROJECTS_DIR = APP_DIR / "projects"
ACTIVE_PROJECT_FILE = PROJECTS_DIR / "active_project.txt"
DEFAULT_OUTPUT_NAME = "final_image_audio.mp4"
DEFAULT_TIMELINE_NAME = "final_image_audio_timeline.csv"
DEFAULT_CONCAT_NAME = "final_image_audio.concat.txt"
DEFAULT_MOTION_CLIP_DIR_NAME = "final_image_audio_motion_clips"
DEFAULT_MASCOT_CACHE_DIR_NAME = "final_image_audio_mascot_cache"
DEFAULT_CAPTION_NAME = "final_image_audio_captions.ass"
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}
MASCOT_EXTENSIONS = {".png", ".webp"}

MOTION_PATTERNS = [
    "slow_zoom_in",
    "slow_zoom_out",
    "pan_left_to_right",
    "pan_right_to_left",
    "pan_top_to_bottom",
    "pan_bottom_to_top",
    "drift_upper_left_to_lower_right",
    "drift_lower_right_to_upper_left",
]


if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))


@dataclass
class TimelineItem:
    scene: dict
    image: Path
    start: float
    duration: float
    motion: str = ""
    mascot: Path | None = None
    frames: int = 0

    @property
    def end(self) -> float:
        return self.start + self.duration


def parse_time_value(value: str) -> float:
    parts = value.strip().split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError(f"Unsupported time value: {value}")


def scene_duration(scene: dict) -> float:
    timecode = str(scene.get("timecode", "")).strip()
    if "-" in timecode:
        start, end = timecode.split("-", 1)
        duration = parse_time_value(end) - parse_time_value(start)
        if duration > 0:
            return duration

    words = len(str(scene.get("narration_cue", "")).split())
    return max(5.0, words / 2.5)


def format_clock(seconds: float) -> str:
    whole = int(seconds)
    millis = int(round((seconds - whole) * 1000))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if millis == 1000:
        secs += 1
        millis = 0
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def load_scenes(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Scene manifest not found: {path}")
    scenes = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(scenes, list) or not scenes:
        raise SystemExit(f"Scene manifest has no scenes: {path}")
    return sorted(scenes, key=lambda item: int(item["scene_number"]))


def default_project_dir() -> Path:
    if ACTIVE_PROJECT_FILE.exists():
        value = ACTIVE_PROJECT_FILE.read_text(encoding="utf-8").strip()
        if value:
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = PROJECTS_DIR / candidate
            if candidate.exists():
                return candidate

    raise SystemExit(
        "No project supplied and no active project found. Pass --project visual-pipeline\\projects\\PROJECT_NAME."
    )


def first_existing_file(directory: Path, extensions: set[str]) -> Path:
    if not directory.exists():
        raise SystemExit(f"Directory not found: {directory}")
    matches = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in extensions)
    if not matches:
        suffixes = ", ".join(sorted(extensions))
        raise SystemExit(f"No file with extensions {suffixes} found in {directory}")
    return matches[0]


def is_local_generated_audio(path: Path) -> bool:
    lower_name = path.name.lower()
    if "chatterbox" in lower_name or "sapi" in lower_name or "local" in lower_name:
        return True

    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    engine = str(metadata.get("engine", ""))
    voice_source = str(metadata.get("voice_source", ""))
    return engine.startswith("chatterbox") or engine == "windows-sapi" or voice_source.startswith("local-")


def preferred_project_audio_file(directory: Path) -> Path:
    if not directory.exists():
        raise SystemExit(f"Directory not found: {directory}")
    matches = [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS]
    if not matches:
        suffixes = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise SystemExit(f"No file with extensions {suffixes} found in {directory}")

    return sorted(
        matches,
        key=lambda path: (
            0 if is_local_generated_audio(path) else 1,
            -path.stat().st_mtime,
            path.name.lower(),
        ),
    )[0]


def select_image(scene: dict, image_dir: Path, attempt: int, image_index: int) -> Path:
    number_prefix = f"{int(scene['scene_number']):02d}_"
    exact_stem = f"{scene_prefix(scene)}_attempt_{attempt:02d}_{image_index:02d}"
    exact_matches = sorted(
        path for path in image_dir.glob(f"{exact_stem}.*") if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if exact_matches:
        return exact_matches[0]

    attempt_pattern = f"{number_prefix}*_attempt_{attempt:02d}_{image_index:02d}.*"
    attempt_matches = sorted(
        path for path in image_dir.glob(attempt_pattern) if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if attempt_matches:
        return attempt_matches[0]

    any_matches = sorted(
        path
        for path in image_dir.glob(f"{number_prefix}*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if any_matches:
        return any_matches[0]

    raise SystemExit(f"No image found for scene {scene['scene_number']:02d} in {image_dir}")


def ffmpeg_path(explicit_path: Path | None) -> str | None:
    if explicit_path:
        return str(explicit_path)

    found = shutil.which("ffmpeg")
    if found:
        return found

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def audio_duration_seconds(ffmpeg: str, audio_path: Path) -> float | None:
    command = [ffmpeg, "-hide_banner", "-i", str(audio_path)]
    result = subprocess.run(command, capture_output=True, text=True)
    output = f"{result.stdout}\n{result.stderr}"
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", output)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def build_timeline(
    scenes: list[dict],
    image_dir: Path,
    attempt: int,
    image_index: int,
    audio_duration: float | None,
    scale_to_audio: bool,
) -> list[TimelineItem]:
    base_durations = [scene_duration(scene) for scene in scenes]
    total_base = sum(base_durations)
    scale = 1.0
    if scale_to_audio and audio_duration and audio_duration > 0 and total_base > 0:
        scale = audio_duration / total_base

    cursor = 0.0
    timeline: list[TimelineItem] = []
    for scene, base_duration in zip(scenes, base_durations):
        duration = max(0.25, base_duration * scale)
        image = select_image(scene, image_dir, attempt, image_index)
        timeline.append(TimelineItem(scene=scene, image=image, start=cursor, duration=duration))
        cursor += duration
    return timeline


def assign_motion_and_frames(timeline: list[TimelineItem], fps: int, motion_enabled: bool) -> None:
    previous_frame = 0
    for item in timeline:
        target_frame = max(previous_frame + 1, math.ceil(item.end * fps))
        item.frames = target_frame - previous_frame
        previous_frame = target_frame
        if motion_enabled:
            scene_number = int(item.scene["scene_number"])
            item.motion = MOTION_PATTERNS[(scene_number - 1) % len(MOTION_PATTERNS)]
        else:
            item.motion = "none"


def ffmpeg_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", r"'\''")


def write_concat_file(path: Path, timeline: list[TimelineItem]) -> None:
    lines: list[str] = []
    for item in timeline:
        lines.append(f"file '{ffmpeg_concat_path(item.image)}'")
        lines.append(f"duration {item.duration:.6f}")

    if timeline:
        lines.append(f"file '{ffmpeg_concat_path(timeline[-1].image)}'")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_timeline_csv(path: Path, timeline: list[TimelineItem]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scene_number",
                "start",
                "end",
                "duration_seconds",
                "frames",
                "motion",
                "mascot",
                "image",
                "title",
                "narration_cue",
            ],
        )
        writer.writeheader()
        for item in timeline:
            writer.writerow(
                {
                    "scene_number": item.scene["scene_number"],
                    "start": format_clock(item.start),
                    "end": format_clock(item.end),
                    "duration_seconds": f"{item.duration:.3f}",
                    "frames": item.frames,
                    "motion": item.motion,
                    "mascot": item.mascot.name if item.mascot else "",
                    "image": str(item.image),
                    "title": item.scene.get("title", ""),
                    "narration_cue": item.scene.get("narration_cue", ""),
                }
            )


def parse_mascot_height_ratio(value: str) -> float:
    try:
        ratio = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Mascot height ratio must be a number.") from exc
    if ratio < 0.1 or ratio > 0.8:
        raise argparse.ArgumentTypeError("Mascot height ratio must be between 0.10 and 0.80.")
    return ratio


def default_mascot_height_ratio(width: int, height: int) -> float:
    return 0.30 if height > width else 0.42


def resolve_input_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    app_relative = APP_DIR / path
    if app_relative.exists():
        return app_relative
    return path


def load_mascot_files(directory: Path) -> list[Path]:
    directory = resolve_input_path(directory)
    if not directory.exists():
        raise SystemExit(f"Mascot directory not found: {directory}")
    files = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in MASCOT_EXTENSIONS)
    if not files:
        suffixes = ", ".join(sorted(MASCOT_EXTENSIONS))
        raise SystemExit(f"No mascot file with extensions {suffixes} found in {directory}")
    return files


def mascot_named(files: list[Path], *needles: str) -> Path | None:
    normalized_needles = [needle.lower().replace("_", "-") for needle in needles]
    for path in files:
        stem = path.stem.lower().replace("_", "-")
        if any(needle in stem for needle in normalized_needles):
            return path
    return None


def choose_mascot(scene: dict, scene_index: int, scene_count: int, files: list[Path]) -> Path:
    text = " ".join(
        [
            str(scene.get("title", "")),
            str(scene.get("narration_cue", "")),
            str(scene.get("scene_id", "")),
        ]
    ).lower()

    happy = mascot_named(files, "happy", "welcome", "welcoming")
    shocked = mascot_named(files, "shock", "shocked")
    laughing = mascot_named(files, "laugh", "laughing")
    thinking = mascot_named(files, "think", "thinking")
    idea = mascot_named(files, "idea", "find")

    if scene_index == 0 or scene_index == scene_count - 1:
        return happy or idea or files[scene_index % len(files)]

    keyword_routes = [
        (
            shocked,
            (
                "shock",
                "sudden",
                "suddenly",
                "crisis",
                "problem",
                "wrong",
                "risk",
                "danger",
                "failed",
                "failure",
                "lost",
                "fear",
            ),
        ),
        (laughing, ("laugh", "funny", "joke", "apparently", "ironic")),
        (
            idea,
            (
                "idea",
                "invent",
                "build",
                "created",
                "founded",
                "started",
                "breakthrough",
                "future",
                "dream",
            ),
        ),
        (
            thinking,
            (
                "why",
                "how",
                "question",
                "lesson",
                "realized",
                "thinking",
                "decision",
                "strategy",
                "plan",
            ),
        ),
        (happy, ("finally", "success", "saved", "home", "welcome", "outro")),
    ]
    for mascot, keywords in keyword_routes:
        if mascot and any(keyword in text for keyword in keywords):
            return mascot

    preferred = [happy, thinking, idea, shocked, laughing]
    fallback = [path for path in preferred if path]
    if fallback:
        return fallback[scene_index % len(fallback)]
    return files[scene_index % len(files)]


def prepare_mascot_image(source: Path, cache_dir: Path) -> Path:
    source = resolve_input_path(source)
    if not source.exists():
        raise SystemExit(f"Mascot image not found: {source}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{source.stem}_trimmed.png"

    try:
        from PIL import Image

        image = Image.open(source).convert("RGBA")
        alpha = image.getchannel("A")
        bbox = alpha.getbbox()
        if bbox:
            width, height = image.size
            padding = max(8, int(min(width, height) * 0.008))
            left = max(0, bbox[0] - padding)
            top = max(0, bbox[1] - padding)
            right = min(width, bbox[2] + padding)
            bottom = min(height, bbox[3] + padding)
            image = image.crop((left, top, right, bottom))
        image.save(target)
        return target
    except Exception as exc:
        print(f"Could not trim mascot image; using original file. Reason: {exc}", file=sys.stderr)
        return source


def assign_mascots(
    timeline: list[TimelineItem],
    mascot_path: Path | None,
    mascot_dir: Path | None,
    cache_dir: Path,
) -> list[Path]:
    if mascot_path and mascot_dir:
        raise SystemExit("Use either --mascot or --mascot-dir, not both.")
    if not mascot_path and not mascot_dir:
        return []

    if mascot_path:
        source = resolve_input_path(mascot_path)
        for item in timeline:
            item.mascot = source
    else:
        files = load_mascot_files(mascot_dir or Path())
        scene_count = len(timeline)
        for index, item in enumerate(timeline):
            item.mascot = choose_mascot(item.scene, index, scene_count, files)

    source_to_prepared: dict[Path, Path] = {}
    for item in timeline:
        if not item.mascot:
            continue
        if item.mascot not in source_to_prepared:
            source_to_prepared[item.mascot] = prepare_mascot_image(item.mascot, cache_dir)
        item.mascot = source_to_prepared[item.mascot]
    return list(source_to_prepared.values())


def resolve_mascot_position(position: str, width: int, height: int) -> str:
    if position != "auto":
        return position
    return "bottom-right"


def mascot_position_expressions(position: str, width: int, height: int, motion_enabled: bool, index: int) -> tuple[str, str]:
    margin_x = max(24, round(width * 0.035))
    margin_y = max(18, round(height * 0.035))
    phase = f"{index * 0.73:.2f}"
    sway = f"{max(4, round(width * 0.004))}*sin(6.28318*t/7+{phase})" if motion_enabled else "0"
    bob = f"{max(3, round(height * 0.003))}*sin(6.28318*t/5+{phase})" if motion_enabled else "0"

    if position == "bottom-left":
        x = f"{margin_x}+{sway}"
    elif position == "bottom-center":
        x = f"(main_w-overlay_w)/2+{sway}"
    else:
        x = f"main_w-overlay_w-{margin_x}+{sway}"
    y = f"main_h-overlay_h-{margin_y}+{bob}"
    return x, y


def mascot_enable_expression(timeline: list[TimelineItem], mascot_path: Path) -> str:
    ranges = [
        (item.start, item.end)
        for item in timeline
        if item.mascot == mascot_path and item.end > item.start
    ]
    if not ranges:
        return "0"
    return "+".join(f"(gte(t,{start:.3f})*lt(t,{end:.3f}))" for start, end in ranges)


def caption_words(text: str) -> list[str]:
    words: list[str] = []
    for raw in re.findall(r"\$?\d+(?:[.,]\d+)*|[A-Za-z][A-Za-z0-9'-]*", text):
        word = raw.strip(".,;:!?\"'()[]{}")
        if word:
            words.append(word)
    return words


def ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    centiseconds = int(round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centis = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def ass_text(text: str) -> str:
    cleaned = text.upper().replace("{", "(").replace("}", ")")
    cleaned = cleaned.replace("\\", "\\\\").replace("\n", r"\N")
    return cleaned


def caption_alignment(position: str) -> tuple[int, int]:
    if position == "center":
        return 5, 0
    if position == "bottom":
        return 2, 96
    return 8, 150


def caption_font_size(width: int, height: int, explicit_size: int | None) -> int:
    if explicit_size:
        return explicit_size
    return max(42, round(min(width, height) * 0.108))


def build_caption_events(timeline: list[TimelineItem], mode: str, words_per_caption: int) -> list[tuple[float, float, str]]:
    events: list[tuple[float, float, str]] = []
    if mode == "none":
        return events

    chunk_size = 1 if mode == "word" else max(1, words_per_caption)
    for item in timeline:
        words = caption_words(str(item.scene.get("narration_cue", "")))
        if not words:
            continue

        word_duration = item.duration / len(words)
        word_index = 0
        while word_index < len(words):
            chunk = words[word_index : word_index + chunk_size]
            start = item.start + word_index * word_duration
            end = item.start + min(len(words), word_index + len(chunk)) * word_duration
            if end - start < 0.18:
                end = min(item.end, start + 0.18)
            events.append((start, min(end, item.end), " ".join(chunk)))
            word_index += len(chunk)
    return events


def write_caption_ass(
    path: Path,
    timeline: list[TimelineItem],
    width: int,
    height: int,
    mode: str,
    words_per_caption: int,
    position: str,
    font_name: str,
    explicit_font_size: int | None,
) -> int:
    events = build_caption_events(timeline, mode, words_per_caption)
    if not events:
        return 0

    path.parent.mkdir(parents=True, exist_ok=True)
    font_size = caption_font_size(width, height, explicit_font_size)
    outline = max(5, round(font_size * 0.14))
    shadow = max(1, round(font_size * 0.035))
    alignment, margin_v = caption_alignment(position)

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: PopCaption,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
            f"-1,0,0,0,100,100,0,0,1,{outline},{shadow},{alignment},64,64,{margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for start, end, text in events:
        if end <= start:
            continue
        effect = r"{\fad(35,65)\fscx106\fscy106\t(0,120,\fscx100\fscy100)}"
        lines.append(
            f"Dialogue: 0,{ass_timestamp(start)},{ass_timestamp(end)},PopCaption,,0,0,0,,"
            f"{effect}{ass_text(text)}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(events)


def ffmpeg_filter_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        value = resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        value = resolved.as_posix()
    value = value.replace("\\", "/")
    value = value.replace("\\", "\\\\").replace("'", r"\'").replace(":", r"\:")
    value = value.replace(",", r"\,").replace(";", r"\;").replace("[", r"\[").replace("]", r"\]")
    return f"'{value}'"


def build_mascot_filter_complex(
    timeline: list[TimelineItem],
    input_start_index: int,
    base_filter: str,
    width: int,
    height: int,
    position: str,
    height_ratio: float,
    motion: str,
    captions_path: Path | None,
) -> tuple[str, list[Path]]:
    unique_mascots: list[Path] = []
    for item in timeline:
        if item.mascot and item.mascot not in unique_mascots:
            unique_mascots.append(item.mascot)

    filters = [f"[0:v]{base_filter}[base0]"]
    current = "base0"

    if unique_mascots:
        resolved_position = resolve_mascot_position(position, width, height)
        mascot_height = max(32, round(height * height_ratio))
        motion_enabled = motion == "ken-burns"

        for index, mascot in enumerate(unique_mascots):
            input_index = input_start_index + index
            phase = f"{index * 0.61:.2f}"
            if motion_enabled:
                height_expr = f"{mascot_height}*(1+0.018*sin(6.28318*t/4.8+{phase}))"
                scale_filter = f"scale=w=-1:h='{height_expr}':eval=frame"
            else:
                scale_filter = f"scale=w=-1:h={mascot_height}"
            filters.append(
                f"[{input_index}:v]setpts=PTS-STARTPTS,format=rgba,{scale_filter},format=rgba[mascot{index}]"
            )

        for index, mascot in enumerate(unique_mascots):
            x_expr, y_expr = mascot_position_expressions(resolved_position, width, height, motion_enabled, index)
            enable_expr = mascot_enable_expression(timeline, mascot)
            next_label = f"ovl{index}"
            filters.append(
                f"[{current}][mascot{index}]"
                f"overlay=x='{x_expr}':y='{y_expr}':eval=frame:enable='{enable_expr}':shortest=1"
                f"[{next_label}]"
            )
            current = next_label

    if captions_path:
        filters.append(f"[{current}]ass={ffmpeg_filter_path(captions_path)}[captioned]")
        current = "captioned"

    filters.append(f"[{current}]format=yuv420p[v]")
    return ";".join(filters), unique_mascots


def motion_filter(motion: str, width: int, height: int, frames: int, fps: int) -> str:
    last = max(frames - 1, 1)
    progress = f"on/{last}"
    center_x = "iw/2-iw/zoom/2"
    center_y = "ih/2-ih/zoom/2"

    if motion == "slow_zoom_in":
        z = f"1.02+0.16*{progress}"
        x = center_x
        y = center_y
    elif motion == "slow_zoom_out":
        z = f"1.18-0.16*{progress}"
        x = center_x
        y = center_y
    elif motion == "pan_left_to_right":
        z = "1.16"
        x = f"(iw-iw/zoom)*{progress}"
        y = center_y
    elif motion == "pan_right_to_left":
        z = "1.16"
        x = f"(iw-iw/zoom)*(1-{progress})"
        y = center_y
    elif motion == "pan_top_to_bottom":
        z = "1.16"
        x = center_x
        y = f"(ih-ih/zoom)*{progress}"
    elif motion == "pan_bottom_to_top":
        z = "1.16"
        x = center_x
        y = f"(ih-ih/zoom)*(1-{progress})"
    elif motion == "drift_upper_left_to_lower_right":
        z = "1.18"
        x = f"(iw-iw/zoom)*{progress}"
        y = f"(ih-ih/zoom)*{progress}"
    elif motion == "drift_lower_right_to_upper_left":
        z = "1.18"
        x = f"(iw-iw/zoom)*(1-{progress})"
        y = f"(ih-ih/zoom)*(1-{progress})"
    else:
        z = "1.04"
        x = center_x
        y = center_y

    # The scale/crop stage makes the image fill the canvas before zoompan,
    # so every later pan/zoom samples inside the image and never reveals a blank edge.
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        f"zoompan=z={z}:x={x}:y={y}:d={frames}:s={width}x{height}:fps={fps},"
        "setsar=1,format=yuv420p"
    )


def motion_clip_path(clip_dir: Path, item: TimelineItem) -> Path:
    return clip_dir / f"scene_{int(item.scene['scene_number']):02d}_{item.motion}.mp4"


def write_motion_concat_file(path: Path, timeline: list[TimelineItem], clip_dir: Path) -> None:
    lines = [f"file '{ffmpeg_concat_path(motion_clip_path(clip_dir, item))}'" for item in timeline]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_motion_clips(
    ffmpeg: str,
    timeline: list[TimelineItem],
    clip_dir: Path,
    width: int,
    height: int,
    fps: int,
    crf: int,
    preset: str,
    overwrite: bool,
    loglevel: str,
) -> None:
    clip_dir.mkdir(parents=True, exist_ok=True)
    total = len(timeline)
    for index, item in enumerate(timeline, start=1):
        clip_path = motion_clip_path(clip_dir, item)
        if clip_path.exists() and not overwrite:
            print(f"Skipping motion clip {index}/{total}: {clip_path}")
            continue

        print(
            f"Rendering motion clip {index}/{total} | "
            f"scene {int(item.scene['scene_number']):02d} | {item.motion}"
        )
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            loglevel,
            "-y" if overwrite else "-n",
            "-loop",
            "1",
            "-i",
            str(item.image),
            "-vf",
            motion_filter(item.motion, width, height, item.frames, fps),
            "-frames:v",
            str(item.frames),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(clip_path),
        ]
        subprocess.run(command, check=True)


def render_motion_video(
    ffmpeg: str,
    concat_path: Path,
    audio_path: Path,
    output_path: Path,
    timeline: list[TimelineItem],
    width: int,
    height: int,
    fps: int,
    crf: int,
    preset: str,
    mascot_position: str,
    mascot_height_ratio: float,
    mascot_motion: str,
    captions_path: Path | None,
    overwrite: bool,
    loglevel: str,
) -> None:
    has_mascot = any(item.mascot for item in timeline)
    has_video_filter = has_mascot or captions_path is not None
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        loglevel,
        "-y" if overwrite else "-n",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_path),
        "-i",
        str(audio_path),
    ]

    if has_video_filter:
        filter_complex, mascot_inputs = build_mascot_filter_complex(
            timeline,
            2,
            "setpts=PTS-STARTPTS,format=rgba",
            width,
            height,
            mascot_position,
            mascot_height_ratio,
            mascot_motion,
            captions_path,
        )
        for mascot_input in mascot_inputs:
            command.extend(["-loop", "1", "-framerate", str(fps), "-i", str(mascot_input)])
        command.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
            ]
        )
    else:
        command.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
            ]
        )

    command.extend(
        [
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_path),
        ]
    )
    print("Combining motion clips with audio:")
    print(" ".join(f'"{part}"' if " " in part else part for part in command))
    subprocess.run(command, check=True)


def render_video(
    ffmpeg: str,
    concat_path: Path,
    audio_path: Path,
    output_path: Path,
    timeline: list[TimelineItem],
    width: int,
    height: int,
    fps: int,
    crf: int,
    preset: str,
    mascot_position: str,
    mascot_height_ratio: float,
    mascot_motion: str,
    captions_path: Path | None,
    overwrite: bool,
    loglevel: str,
) -> None:
    scale_filter = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps},format=yuv420p"
    )
    base_filter = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps},format=rgba"
    )
    has_mascot = any(item.mascot for item in timeline)
    has_video_filter = has_mascot or captions_path is not None
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        loglevel,
        "-y" if overwrite else "-n",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_path),
        "-i",
        str(audio_path),
    ]

    if has_video_filter:
        filter_complex, mascot_inputs = build_mascot_filter_complex(
            timeline,
            2,
            base_filter,
            width,
            height,
            mascot_position,
            mascot_height_ratio,
            mascot_motion,
            captions_path,
        )
        for mascot_input in mascot_inputs:
            command.extend(["-loop", "1", "-framerate", str(fps), "-i", str(mascot_input)])
        command.extend(["-filter_complex", filter_complex, "-map", "[v]", "-map", "1:a:0"])
    else:
        command.extend(["-map", "0:v:0", "-map", "1:a:0", "-vf", scale_filter])

    command.extend(
        [
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_path),
        ]
    )
    print("Running:")
    print(" ".join(f'"{part}"' if " " in part else part for part in command))
    subprocess.run(command, check=True)


def parse_size(value: str) -> tuple[int, int]:
    presets = {
        "16:9": (1920, 1080),
        "9:16": (1080, 1920),
        "1:1": (1080, 1080),
    }
    if value in presets:
        return presets[value]
    match = re.fullmatch(r"(\d+)x(\d+)", value)
    if not match:
        raise argparse.ArgumentTypeError("Use 16:9, 9:16, 1:1, or WIDTHxHEIGHT.")
    width, height = map(int, match.groups())
    if width < 16 or height < 16:
        raise argparse.ArgumentTypeError("Width and height must be at least 16.")
    return width, height


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compose one narrated video from project scene images and a voice-over audio file."
    )
    parser.add_argument("--project", type=Path)
    parser.add_argument("--scenes", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timeline-csv", type=Path)
    parser.add_argument("--concat-file", type=Path)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--image-index", type=int, default=1)
    parser.add_argument("--size", type=parse_size, default=(1920, 1080))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--motion", choices=["ken-burns", "none"], default="ken-burns")
    parser.add_argument("--motion-clips", type=Path)
    parser.add_argument("--mascot", type=Path, help="Overlay one transparent mascot image on top of the final video.")
    parser.add_argument("--mascot-dir", type=Path, help="Overlay mascot poses from a directory and switch by scene.")
    parser.add_argument(
        "--mascot-position",
        choices=["auto", "bottom-right", "bottom-left", "bottom-center"],
        default="auto",
    )
    parser.add_argument("--mascot-height-ratio", type=parse_mascot_height_ratio)
    parser.add_argument("--mascot-motion", choices=["ken-burns", "none"], default="ken-burns")
    parser.add_argument("--captions", choices=["none", "word", "phrase"], default="none")
    parser.add_argument("--captions-file", type=Path)
    parser.add_argument("--caption-position", choices=["top", "center", "bottom"], default="top")
    parser.add_argument("--caption-font", default="Arial Black")
    parser.add_argument("--caption-font-size", type=int)
    parser.add_argument("--caption-words", type=int, default=2)
    parser.add_argument("--ffmpeg-loglevel", default="error")
    parser.add_argument(
        "--duration-mode",
        choices=["scale-to-audio", "timecode"],
        default="scale-to-audio",
        help="scale-to-audio keeps scene proportions from manifest timecodes and stretches them to the voice-over length.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project = args.project or default_project_dir()
    scenes_path = args.scenes or project / "scenes" / "nvidia-scenes.json"
    image_dir = args.images or project / "images"
    voice_dir = project / "voices"
    audio_path = args.audio or preferred_project_audio_file(voice_dir)
    out_dir = project / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out or out_dir / DEFAULT_OUTPUT_NAME
    timeline_csv = args.timeline_csv or out_dir / DEFAULT_TIMELINE_NAME
    concat_file = args.concat_file or out_dir / DEFAULT_CONCAT_NAME
    motion_clip_dir = args.motion_clips or out_dir / DEFAULT_MOTION_CLIP_DIR_NAME
    mascot_cache_dir = APP_DIR / "outputs" / DEFAULT_MASCOT_CACHE_DIR_NAME / project.name
    captions_path = args.captions_file or output_path.with_suffix(".ass")

    ffmpeg = ffmpeg_path(args.ffmpeg)
    audio_duration = None
    if ffmpeg:
        audio_duration = audio_duration_seconds(ffmpeg, audio_path)

    width, height = args.size
    mascot_height_ratio = args.mascot_height_ratio or default_mascot_height_ratio(width, height)
    scenes = load_scenes(scenes_path)
    timeline = build_timeline(
        scenes,
        image_dir,
        args.attempt,
        args.image_index,
        audio_duration,
        args.duration_mode == "scale-to-audio",
    )
    assign_motion_and_frames(timeline, args.fps, args.motion == "ken-burns")
    mascot_inputs = assign_mascots(timeline, args.mascot, args.mascot_dir, mascot_cache_dir)
    caption_count = 0
    active_captions_path = None
    if args.captions != "none":
        caption_count = write_caption_ass(
            captions_path,
            timeline,
            width,
            height,
            args.captions,
            max(1, args.caption_words),
            args.caption_position,
            args.caption_font,
            args.caption_font_size,
        )
        if caption_count:
            active_captions_path = captions_path
    write_timeline_csv(timeline_csv, timeline)
    if args.motion == "ken-burns":
        write_motion_concat_file(concat_file, timeline, motion_clip_dir)
    else:
        write_concat_file(concat_file, timeline)

    total_timeline = timeline[-1].end if timeline else 0.0
    print(f"Scenes: {len(timeline)}")
    print(f"Audio: {audio_path}")
    print(f"Audio duration: {format_clock(audio_duration) if audio_duration else 'unknown'}")
    print(f"Timeline duration: {format_clock(total_timeline)}")
    print(f"Motion: {args.motion}")
    print(f"Timeline CSV: {timeline_csv}")
    print(f"Concat file: {concat_file}")
    if args.motion == "ken-burns":
        print(f"Motion clips: {motion_clip_dir}")
    if mascot_inputs:
        print(f"Mascot overlay: {len(mascot_inputs)} pose(s), position {args.mascot_position}")
    if active_captions_path:
        print(f"Captions: {caption_count} cue(s), {active_captions_path}")

    if args.dry_run:
        print(f"Dry run only. Output would be: {output_path}")
        return

    if not ffmpeg:
        raise SystemExit(
            "ffmpeg not found. Install ffmpeg, or install the bundled binary package with:\n"
            "python -m pip install --target visual-pipeline\\.vendor imageio-ffmpeg"
        )

    if args.motion == "ken-burns":
        render_motion_clips(
            ffmpeg,
            timeline,
            motion_clip_dir,
            width,
            height,
            args.fps,
            args.crf,
            args.preset,
            args.overwrite,
            args.ffmpeg_loglevel,
        )
        render_motion_video(
            ffmpeg,
            concat_file,
            audio_path,
            output_path,
            timeline,
            width,
            height,
            args.fps,
            args.crf,
            args.preset,
            args.mascot_position,
            mascot_height_ratio,
            args.mascot_motion,
            active_captions_path,
            args.overwrite,
            args.ffmpeg_loglevel,
        )
    else:
        render_video(
            ffmpeg,
            concat_file,
            audio_path,
            output_path,
            timeline,
            width,
            height,
            args.fps,
            args.crf,
            args.preset,
            args.mascot_position,
            mascot_height_ratio,
            args.mascot_motion,
            active_captions_path,
            args.overwrite,
            args.ffmpeg_loglevel,
        )
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
