import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
SCRIPTS_DIR = APP_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from media_naming import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, image_stem, scene_prefix, slugify, video_filename  # noqa: E402

LEGACY_SCENES_PATH = APP_DIR / "scenes" / "nvidia-scenes.json"
LEGACY_IMAGE_PROMPTS_DIR = APP_DIR / "scenes" / "image-prompts"
LEGACY_VIDEO_PROMPTS_DIR = APP_DIR / "scenes" / "video-prompts"
LEGACY_FAL_IMAGE_OUTPUT_DIR = APP_DIR / "outputs" / "fal-images"
LEGACY_FAL_VIDEO_OUTPUT_DIR = APP_DIR / "outputs" / "fal-videos"
PROJECTS_DIR = APP_DIR / "projects"
ACTIVE_PROJECT_FILE = PROJECTS_DIR / "active_project.txt"
ENV_PATH = APP_DIR / ".env"
MASCOT_DIR = APP_DIR / "youtube-mascot"
VOICE_REFERENCES_DIR = APP_DIR / "voice-references"
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}
IMAGE_MODELS = [
    "fal-ai/flux/schnell",
    "fal-ai/flux/dev",
]
VIDEO_MODELS = [
    "fal-ai/wan-25-preview/text-to-video",
    "bytedance/seedance-2.0/fast/text-to-video",
]
FORMAT_ASPECT_RATIOS = {
    "Long-form video (16:9)": "16:9",
    "Shorts/Reels/TikTok (9:16)": "9:16",
}
LONG_FORM_MAX_SCENES = 80
LONG_FORM_MIN_CHARS = 10_000
LONG_FORM_MAX_CHARS = 15_000
SHORT_FORM_TARGET_CHARS = 500
SHORT_FORM_MIN_CHARS = 450
SHORT_FORM_MAX_CHARS = 650


def output_format_for_aspect(aspect_ratio: str) -> str:
    for label, value in FORMAT_ASPECT_RATIOS.items():
        if value == aspect_ratio:
            return label
    return "Long-form video (16:9)"


def detect_manifest_aspect_ratio(scenes: list[dict]) -> str:
    for scene in scenes:
        aspect_ratio = scene.get("frame_aspect_ratio")
        if aspect_ratio in {"16:9", "9:16"}:
            return aspect_ratio

    sample = " ".join(
        f"{scene.get('image_prompt', '')} {scene.get('video_prompt', '')}"
        for scene in scenes[:5]
    ).lower()
    first_portrait = sample.find("9:16")
    first_landscape = sample.find("16:9")
    if first_portrait >= 0 and (first_landscape < 0 or first_portrait < first_landscape):
        return "9:16"
    return "16:9"


def select_index(options: list[str], value: str) -> int:
    return options.index(value) if value in options else 0


def sync_session_default(state_key: str, signature_key: str, signature: str, value: str) -> None:
    if st.session_state.get(signature_key) != signature:
        st.session_state[state_key] = value
        st.session_state[signature_key] = signature


def uploaded_text(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    return uploaded_file.getvalue().decode("utf-8", errors="ignore").strip()


def transcript_length_guidance(char_count: int, frame_aspect_ratio: str) -> tuple[str, str]:
    if char_count <= 0:
        if frame_aspect_ratio == "16:9":
            return "info", "Long-form target: 10,000-15,000 characters."
        return "info", "Short-form target: about 500 characters."

    if frame_aspect_ratio == "16:9":
        if LONG_FORM_MIN_CHARS <= char_count <= LONG_FORM_MAX_CHARS:
            return "success", f"Transcript length: {char_count:,} chars. Good for long-form."
        if char_count < LONG_FORM_MIN_CHARS:
            missing = LONG_FORM_MIN_CHARS - char_count
            return "warning", f"Transcript length: {char_count:,} chars. Long-form target needs about {missing:,} more chars."
        extra = char_count - LONG_FORM_MAX_CHARS
        return "warning", f"Transcript length: {char_count:,} chars. Long-form target is about {extra:,} chars over."

    if SHORT_FORM_MIN_CHARS <= char_count <= SHORT_FORM_MAX_CHARS:
        return "success", f"Transcript length: {char_count:,} chars. Good for Shorts."
    if char_count < SHORT_FORM_MIN_CHARS:
        missing = SHORT_FORM_TARGET_CHARS - char_count
        return "warning", f"Transcript length: {char_count:,} chars. Shorts target is about {max(0, missing):,} more chars."
    extra = char_count - SHORT_FORM_TARGET_CHARS
    return "warning", f"Transcript length: {char_count:,} chars. Shorts target is about {extra:,} chars over."


def load_dotenv(path: Path = ENV_PATH) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def has_real_api_key() -> bool:
    env_values = load_dotenv()
    key = env_values.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
    return key.strip() not in {
        "",
        "buraya_google_api_key",
        "your_google_ai_studio_or_gemini_api_key_here",
    }


def has_real_fal_key() -> bool:
    env_values = load_dotenv()
    key = env_values.get("FAL_AI_API_KEY") or env_values.get("FAL_KEY") or os.environ.get("FAL_AI_API_KEY") or os.environ.get("FAL_KEY", "")
    return key.strip() not in {
        "",
        "buraya_fal_api_key",
        "your_fal_api_key_here",
    }


def create_project_dir(story_title: str) -> Path:
    slug = slugify(story_title or "untitled-story", max_length=64) or "untitled-story"
    project_dir = PROJECTS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{slug}"
    for child in ["transcript", "scenes", "images", "videos", "voices"]:
        (project_dir / child).mkdir(parents=True, exist_ok=True)
    return project_dir


def set_active_project(project_dir: Path) -> None:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    ACTIVE_PROJECT_FILE.write_text(project_dir.name, encoding="utf-8")
    st.session_state["active_project_dir"] = str(project_dir)


def get_active_project_dir() -> Path | None:
    session_value = st.session_state.get("active_project_dir")
    candidates: list[Path] = []
    if session_value:
        candidates.append(Path(session_value))
    if ACTIVE_PROJECT_FILE.exists():
        saved_name = ACTIVE_PROJECT_FILE.read_text(encoding="utf-8").strip()
        if saved_name:
            saved_path = Path(saved_name)
            candidates.append(saved_path if saved_path.is_absolute() else PROJECTS_DIR / saved_path)

    for candidate in candidates:
        if (candidate / "scenes" / "nvidia-scenes.json").exists():
            return candidate
    return None


def active_paths() -> dict[str, Path | None]:
    project_dir = get_active_project_dir()
    if project_dir is not None:
        return {
            "project": project_dir,
            "scenes": project_dir / "scenes" / "nvidia-scenes.json",
            "image_prompts": project_dir / "scenes" / "image-prompts",
            "video_prompts": project_dir / "scenes" / "video-prompts",
            "images": project_dir / "images",
            "videos": project_dir / "videos",
        }
    return {
        "project": None,
        "scenes": LEGACY_SCENES_PATH,
        "image_prompts": LEGACY_IMAGE_PROMPTS_DIR,
        "video_prompts": LEGACY_VIDEO_PROMPTS_DIR,
        "images": LEGACY_FAL_IMAGE_OUTPUT_DIR,
        "videos": LEGACY_FAL_VIDEO_OUTPUT_DIR,
    }


@st.cache_data(show_spinner=False)
def load_scenes(scene_manifest: str) -> list[dict]:
    scene_path = Path(scene_manifest)
    if not scene_path.exists():
        return []
    return json.loads(scene_path.read_text(encoding="utf-8"))


def scene_dataframe(scenes: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "scene": item["scene_number"],
                "timecode": item["timecode"],
                "title": item["title"],
                "narration": item["narration_cue"],
            }
            for item in scenes
        ]
    )


def load_scenes_uncached(scene_manifest: Path) -> list[dict]:
    if not scene_manifest.exists():
        return []
    try:
        return json.loads(scene_manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def run_command(args: list[str], env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        args,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=7200,
    )


def rebuild_manifest() -> subprocess.CompletedProcess[str]:
    return run_command([sys.executable, "visual-pipeline/scripts/extract_scene_prompts.py"])


def flatten_outputs() -> subprocess.CompletedProcess[str]:
    return run_command([sys.executable, "visual-pipeline/scripts/flatten_gemini_outputs.py"])


def rename_outputs(scene_manifest: Path, image_dir: Path, video_dir: Path) -> subprocess.CompletedProcess[str]:
    return run_command(
        [
            sys.executable,
            "visual-pipeline/scripts/rename_media_outputs.py",
            "--scenes",
            str(scene_manifest),
            "--images",
            str(image_dir),
            "--videos",
            str(video_dir),
        ]
    )


def build_prompts_from_transcript(
    transcript_text: str,
    story_title: str,
    prompt_model: str,
    target_seconds: int,
    max_scenes: int,
    frame_aspect_ratio: str,
    visual_style: str,
    character_reference: str,
    environment_reference: str,
    fallback_on_error: bool,
    progress_table=None,
    progress_status=None,
) -> subprocess.CompletedProcess[str]:
    project_dir = create_project_dir(story_title)
    transcript_path = project_dir / "transcript" / "source-transcript.txt"
    transcript_path.write_text(transcript_text, encoding="utf-8")

    args = [
        sys.executable,
        "visual-pipeline/scripts/transcript_to_scene_prompts.py",
        "--transcript",
        str(transcript_path),
        "--out",
        str(project_dir / "scenes"),
        "--story-title",
        story_title or "Untitled Story",
        "--model",
        prompt_model,
        "--target-seconds",
        str(target_seconds),
        "--frame-aspect-ratio",
        frame_aspect_ratio,
    ]
    if frame_aspect_ratio == "16:9":
        max_scenes = LONG_FORM_MAX_SCENES if max_scenes <= 0 else min(max_scenes, LONG_FORM_MAX_SCENES)
    if max_scenes > 0:
        args.extend(["--max-scenes", str(max_scenes)])
    if visual_style.strip():
        args.extend(["--visual-style", visual_style.strip()])
    if character_reference.strip():
        args.extend(["--character-reference", character_reference.strip()])
    if environment_reference.strip():
        args.extend(["--environment-reference", environment_reference.strip()])
    if fallback_on_error:
        args.append("--fallback-on-error")
    manifest_path = project_dir / "scenes" / "nvidia-scenes.json"
    stdout_path = project_dir / "scenes" / "prompt-generation.out.log"
    stderr_path = project_dir / "scenes" / "prompt-generation.err.log"

    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open("w", encoding="utf-8") as stderr_handle:
        process = subprocess.Popen(
            args,
            cwd=PROJECT_ROOT,
            text=True,
            stdout=stdout_handle,
            stderr=stderr_handle,
        )
        last_count = -1
        while process.poll() is None:
            partial_scenes = load_scenes_uncached(manifest_path)
            if partial_scenes and len(partial_scenes) != last_count:
                last_count = len(partial_scenes)
                if progress_status is not None:
                    progress_status.info(f"Generated {last_count} scene prompt(s)...")
                if progress_table is not None:
                    progress_table.dataframe(
                        scene_dataframe(partial_scenes),
                        use_container_width=True,
                        hide_index=True,
                        height=440,
                    )
            time.sleep(1.0)

    stdout = stdout_path.read_text(encoding="utf-8") if stdout_path.exists() else ""
    stderr = stderr_path.read_text(encoding="utf-8") if stderr_path.exists() else ""
    result = subprocess.CompletedProcess(args=args, returncode=process.returncode or 0, stdout=stdout, stderr=stderr)
    final_scenes = load_scenes_uncached(manifest_path)
    if final_scenes and progress_table is not None:
        progress_table.dataframe(scene_dataframe(final_scenes), use_container_width=True, hide_index=True, height=440)
    if final_scenes and progress_status is not None:
        progress_status.info(f"Generated {len(final_scenes)} scene prompt(s).")
    if result.returncode == 0:
        set_active_project(project_dir)
    return result


def generation_args(
    copies: int,
    model: str,
    aspect_ratio: str,
    sleep_seconds: float,
    retry_count: int,
    retry_wait: float,
    continue_on_quota: bool,
    overwrite: bool,
) -> list[str]:
    args = [
        "--copies",
        str(copies),
        "--model",
        model,
        "--aspect-ratio",
        aspect_ratio,
        "--sleep",
        str(sleep_seconds),
        "--retry-count",
        str(retry_count),
        "--retry-wait",
        str(retry_wait),
    ]
    if continue_on_quota:
        args.append("--continue-on-quota")
    if overwrite:
        args.append("--overwrite")
    return args


def generate_images(
    scene_number: int,
    copies: int,
    model: str,
    aspect_ratio: str,
    sleep_seconds: float,
    retry_count: int,
    retry_wait: float,
    continue_on_quota: bool,
    overwrite: bool,
    scene_manifest: Path,
    image_dir: Path,
) -> subprocess.CompletedProcess[str]:
    image_dir.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        "visual-pipeline/scripts/generate_fal_images.py",
        "--scenes",
        str(scene_manifest),
        "--out",
        str(image_dir),
        "--scene",
        str(scene_number),
    ]
    args.extend(generation_args(copies, model, aspect_ratio, sleep_seconds, retry_count, retry_wait, continue_on_quota, overwrite))
    return run_command(args)


def generate_range(
    start: int,
    end: int,
    copies: int,
    model: str,
    aspect_ratio: str,
    sleep_seconds: float,
    retry_count: int,
    retry_wait: float,
    continue_on_quota: bool,
    overwrite: bool,
    scene_manifest: Path,
    image_dir: Path,
) -> subprocess.CompletedProcess[str]:
    image_dir.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        "visual-pipeline/scripts/generate_fal_images.py",
        "--scenes",
        str(scene_manifest),
        "--out",
        str(image_dir),
        "--start",
        str(start),
        "--end",
        str(end),
    ]
    args.extend(generation_args(copies, model, aspect_ratio, sleep_seconds, retry_count, retry_wait, continue_on_quota, overwrite))
    return run_command(
        args
    )


def video_generation_args(
    model: str,
    aspect_ratio: str,
    duration_seconds: int,
    resolution: str,
    poll_seconds: int,
    generate_audio: bool,
    overwrite: bool,
) -> list[str]:
    args = [
        "--model",
        model,
        "--aspect-ratio",
        aspect_ratio,
        "--duration-seconds",
        str(duration_seconds),
        "--resolution",
        resolution,
        "--poll-seconds",
        str(poll_seconds),
    ]
    if generate_audio:
        args.append("--generate-audio")
    if overwrite:
        args.append("--overwrite")
    return args


def generate_video(
    scene_number: int,
    model: str,
    aspect_ratio: str,
    duration_seconds: int,
    resolution: str,
    poll_seconds: int,
    generate_audio: bool,
    overwrite: bool,
    scene_manifest: Path,
    video_dir: Path,
) -> subprocess.CompletedProcess[str]:
    video_dir.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        "visual-pipeline/scripts/generate_fal_videos.py",
        "--scenes",
        str(scene_manifest),
        "--out",
        str(video_dir),
        "--scene",
        str(scene_number),
    ]
    args.extend(video_generation_args(model, aspect_ratio, duration_seconds, resolution, poll_seconds, generate_audio, overwrite))
    return run_command(args)


def generate_video_range(
    start: int,
    end: int,
    model: str,
    aspect_ratio: str,
    duration_seconds: int,
    resolution: str,
    poll_seconds: int,
    generate_audio: bool,
    overwrite: bool,
    scene_manifest: Path,
    video_dir: Path,
) -> subprocess.CompletedProcess[str]:
    video_dir.mkdir(parents=True, exist_ok=True)
    args = [
        sys.executable,
        "visual-pipeline/scripts/generate_fal_videos.py",
        "--scenes",
        str(scene_manifest),
        "--out",
        str(video_dir),
        "--start",
        str(start),
        "--end",
        str(end),
    ]
    args.extend(video_generation_args(model, aspect_ratio, duration_seconds, resolution, poll_seconds, generate_audio, overwrite))
    return run_command(args)


def voice_filename(uploaded_name: str) -> str:
    source = Path(uploaded_name)
    suffix = source.suffix.lower()
    stem = slugify(source.stem or "voice-over", max_length=80)
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{stem}{suffix}"


def voice_reference_filename(uploaded_name: str) -> str:
    source = Path(uploaded_name)
    suffix = source.suffix.lower()
    stem = slugify(source.stem or "reference-voice", max_length=80)
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_reference-{stem}{suffix}"


def save_uploaded_voice(project_dir: Path, uploaded_file) -> Path:
    voice_dir = project_dir / "voices"
    voice_dir.mkdir(parents=True, exist_ok=True)
    target = voice_dir / voice_filename(uploaded_file.name)
    target.write_bytes(uploaded_file.getbuffer())
    return target


def save_uploaded_voice_reference(project_dir: Path, uploaded_file) -> Path:
    reference_dir = project_dir / "voices" / "references"
    reference_dir.mkdir(parents=True, exist_ok=True)
    target = reference_dir / voice_reference_filename(uploaded_file.name)
    target.write_bytes(uploaded_file.getbuffer())
    return target


def is_local_generated_voice(path: Path) -> bool:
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


def project_voice_sort_key(path: Path) -> tuple[int, float, str]:
    return (
        0 if is_local_generated_voice(path) else 1,
        -path.stat().st_mtime,
        path.name.lower(),
    )


def project_voice_files(project_dir: Path) -> list[Path]:
    voice_dir = project_dir / "voices"
    if not voice_dir.exists():
        return []
    return sorted(
        [
            path
            for path in voice_dir.iterdir()
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        ],
        key=project_voice_sort_key,
    )


def voice_reference_files(project_dir: Path) -> list[tuple[str, Path]]:
    references: list[tuple[str, Path]] = []
    roots = [
        ("Global", VOICE_REFERENCES_DIR),
        ("Project", project_dir / "voices" / "references"),
    ]
    for label, root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                references.append((f"{label}: {path.relative_to(root)}", path))
    return references


def voice_label(path: Path, project_dir: Path) -> str:
    try:
        return str(path.relative_to(project_dir))
    except ValueError:
        return str(path)


def ensure_wav_name(filename: str, default_name: str) -> str:
    safe_name = Path(filename.strip() or default_name).name
    if Path(safe_name).suffix.lower() != ".wav":
        safe_name = f"{Path(safe_name).stem}.wav"
    return safe_name


def generate_chatterbox_voice(
    project_dir: Path,
    output_path: Path,
    engine: str,
    audio_prompt_path: Path | None,
    device: str,
    tag_pass: str,
    chunk_chars: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    seed: int | None,
    sapi_voice: str,
    sapi_rate: int,
    sapi_volume: int,
) -> subprocess.CompletedProcess[str]:
    args = [
        sys.executable,
        "visual-pipeline/scripts/generate_chatterbox_voice.py",
        "--project",
        str(project_dir),
        "--engine",
        engine,
        "--out",
        str(output_path),
        "--device",
        device,
        "--tag-pass",
        tag_pass,
        "--chunk-chars",
        str(chunk_chars),
        "--temperature",
        f"{temperature:.2f}",
        "--top-p",
        f"{top_p:.2f}",
        "--repetition-penalty",
        f"{repetition_penalty:.2f}",
    ]
    if audio_prompt_path is not None:
        args.extend(["--audio-prompt", str(audio_prompt_path)])
    if seed is not None:
        args.extend(["--seed", str(seed)])
    if engine == "sapi":
        args.extend(["--sapi-rate", str(sapi_rate), "--sapi-volume", str(sapi_volume)])
        if sapi_voice:
            args.extend(["--sapi-voice", sapi_voice])
    hf_home = APP_DIR / ".hf-cache"
    return run_command(
        args,
        env_overrides={
            "HF_HOME": str(hf_home),
            "HF_HUB_CACHE": str(hf_home / "hub"),
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TRANSFORMERS_VERBOSITY": "error",
            "DIFFUSERS_VERBOSITY": "error",
        },
    )


def mascot_files() -> list[Path]:
    if not MASCOT_DIR.exists():
        return []
    return sorted(path for path in MASCOT_DIR.iterdir() if path.is_file() and path.suffix.lower() in {".png", ".webp"})


def compose_final_video(
    project_dir: Path,
    audio_path: Path,
    output_path: Path,
    size: str,
    motion: str,
    overwrite: bool,
    preset: str,
    crf: int,
    mascot_mode: str,
    mascot_file: Path | None,
    mascot_position: str,
    mascot_height_ratio: float,
    captions_mode: str,
    caption_position: str,
    caption_words: int,
) -> subprocess.CompletedProcess[str]:
    args = [
        sys.executable,
        "visual-pipeline/scripts/compose_image_audio_video.py",
        "--project",
        str(project_dir),
        "--audio",
        str(audio_path),
        "--out",
        str(output_path),
        "--size",
        size,
        "--motion",
        motion,
        "--preset",
        preset,
        "--crf",
        str(crf),
    ]
    if mascot_mode == "auto" and MASCOT_DIR.exists():
        args.extend(["--mascot-dir", str(MASCOT_DIR)])
    elif mascot_mode == "single" and mascot_file is not None:
        args.extend(["--mascot", str(mascot_file)])
    if mascot_mode != "off":
        args.extend(
            [
                "--mascot-position",
                mascot_position,
                "--mascot-height-ratio",
                f"{mascot_height_ratio:.2f}",
                "--mascot-motion",
                "ken-burns",
            ]
        )
    if captions_mode != "none":
        args.extend(
            [
                "--captions",
                captions_mode,
                "--caption-position",
                caption_position,
                "--caption-words",
                str(caption_words),
            ]
        )
    if overwrite:
        args.append("--overwrite")
    return run_command(args)


def path_text(path: Path) -> str:
    return str(path.resolve())


def count_scene_images(scene_id: str, image_dir: Path) -> int:
    try:
        scene_number = int(scene_id.split("_", 2)[1])
    except (IndexError, ValueError):
        return 0
    return sum(1 for path in image_dir.glob(f"{scene_number:02d}_*.*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def count_scene_videos(scene: dict, video_dir: Path) -> int:
    prefix = scene_prefix(scene)
    return sum(1 for path in video_dir.glob(f"{prefix}*") if path.suffix.lower() in VIDEO_EXTENSIONS)


st.set_page_config(
    page_title="Arcana Visual Pipeline",
    page_icon="A",
    layout="wide",
)

st.title("Arcana Visual Pipeline")
st.caption("Scene-by-scene prompt browser with Gemini prompt automation and fal.ai media generation.")

paths = active_paths()
scene_manifest = paths["scenes"]
image_prompts_dir = paths["image_prompts"]
video_prompts_dir = paths["video_prompts"]
image_output_dir = paths["images"]
video_output_dir = paths["videos"]
active_project = paths["project"]
sidebar_scenes = load_scenes(str(scene_manifest))
manifest_aspect_ratio = detect_manifest_aspect_ratio(sidebar_scenes)
manifest_signature = f"{Path(scene_manifest)}::{manifest_aspect_ratio}"

with st.expander("Transcript Automation", expanded=False):
    st.markdown("**Upload or paste a transcript, then let LangGraph + Gemini build the scene prompts.**")
    transcript_file = st.file_uploader("Transcript file", type=["txt", "md", "srt", "vtt"])
    pasted_transcript = st.text_area("Or paste transcript", height=180)

    auto_col_1, auto_col_2, auto_col_3, auto_col_4 = st.columns(4)
    with auto_col_1:
        auto_story_title = st.text_input("Story title", value="Untitled Story")
    with auto_col_2:
        auto_prompt_model = st.text_input("Prompt model", value="gemini-2.5-flash")
    with auto_col_3:
        auto_target_seconds = st.number_input("Target seconds per scene", min_value=5, max_value=14, value=8, step=1)
    with auto_col_4:
        auto_output_format = st.selectbox("Output format", list(FORMAT_ASPECT_RATIOS.keys()), index=0, key="auto_output_format")
    auto_frame_aspect_ratio = FORMAT_ASPECT_RATIOS[auto_output_format]
    auto_long_form = auto_frame_aspect_ratio == "16:9"
    auto_max_scene_limit = LONG_FORM_MAX_SCENES if auto_long_form else 200
    auto_default_max_scenes = LONG_FORM_MAX_SCENES if auto_long_form else 0
    uploaded_transcript_text = uploaded_text(transcript_file)
    preview_transcript_text = uploaded_transcript_text or pasted_transcript.strip()
    length_level, length_message = transcript_length_guidance(len(preview_transcript_text), auto_frame_aspect_ratio)
    if length_level == "success":
        st.success(length_message)
    elif length_level == "warning":
        st.warning(length_message)
    else:
        st.info(length_message)

    auto_col_5, auto_col_6 = st.columns([0.25, 0.75])
    with auto_col_5:
        auto_max_scenes = st.number_input(
            "Max scenes",
            min_value=0,
            max_value=auto_max_scene_limit,
            value=auto_default_max_scenes,
            step=1,
            key=f"auto_max_scenes_{auto_frame_aspect_ratio}",
            help="Long-form 16:9 prompt generation is capped at 80 scenes.",
        )
    with auto_col_6:
        auto_visual_style = st.text_area(
            "Master visual prompt / style",
            value="premium cinematic business documentary, realistic, dark neutral palette with controlled accent light",
            height=90,
        )
    auto_environment_reference = st.text_area(
        "Environment consistency notes",
        value="",
        height=100,
        placeholder=(
            "Optional. Example: cozy school world, same classroom/cafeteria/school gate layout, "
            "warm pastel palette, soft golden sunlight, consistent props and weather."
        ),
    )
    auto_character_reference = st.text_area(
        "Character consistency notes",
        value="",
        height=110,
        placeholder=(
            "Optional. Example: Milo: tiny cat, big round glasses, neat blue sweater, red backpack. "
            "Luna: sweet girl cat, pink dress, little bow."
        ),
    )
    auto_fallback = st.checkbox("Use local draft prompts if Gemini quota fails", value=True)
    auto_generate_images = st.checkbox("Generate images after prompt manifest", value=False)

    if st.button("Build scene prompts from transcript", type="primary"):
        transcript_text = pasted_transcript.strip()
        if transcript_file is not None:
            transcript_text = uploaded_transcript_text

        if not transcript_text:
            st.error("Upload or paste a transcript first.")
        elif not has_real_api_key():
            st.error("Add GEMINI_API_KEY to visual-pipeline/.env before running transcript automation.")
        else:
            progress_status = st.empty()
            progress_table = st.empty()
            with st.spinner("Splitting transcript and writing scene prompts..."):
                result = build_prompts_from_transcript(
                    transcript_text,
                    auto_story_title,
                    auto_prompt_model,
                    int(auto_target_seconds),
                    int(auto_max_scenes),
                    auto_frame_aspect_ratio,
                    auto_visual_style,
                    auto_character_reference,
                    auto_environment_reference,
                    auto_fallback,
                    progress_table,
                    progress_status,
                )
            if result.returncode == 0:
                st.cache_data.clear()
                paths = active_paths()
                scene_manifest = paths["scenes"]
                image_prompts_dir = paths["image_prompts"]
                video_prompts_dir = paths["video_prompts"]
                image_output_dir = paths["images"]
                video_output_dir = paths["videos"]
                active_project = paths["project"]
                st.success(result.stdout.strip() or "Scene prompts generated.")
                st.info(f"Active project folder: {path_text(Path(active_project))}")
                if auto_generate_images:
                    if not has_real_fal_key():
                        st.error("Scene prompts were generated, but FAL_AI_API_KEY is missing for image generation.")
                    else:
                        generated_scenes = json.loads(Path(scene_manifest).read_text(encoding="utf-8"))
                        with st.spinner("Generating images for the new scene manifest with fal.ai..."):
                            image_result = generate_range(
                                1,
                                len(generated_scenes),
                                1,
                                "fal-ai/flux/schnell",
                                auto_frame_aspect_ratio,
                                20.0,
                                2,
                                90.0,
                                False,
                                False,
                                Path(scene_manifest),
                                Path(image_output_dir),
                            )
                        if image_result.returncode == 0:
                            st.success("Images generated for the new transcript.")
                            st.code(image_result.stdout or "No stdout.", language="text")
                        else:
                            st.error("Image generation failed.")
                            st.code(image_result.stderr or image_result.stdout, language="text")
            else:
                st.error("Transcript automation failed.")
                st.code(result.stderr or result.stdout, language="text")

with st.sidebar:
    st.header("Pipeline")
    api_status = "Ready" if has_real_api_key() else "Missing API key"
    fal_status = "Ready" if has_real_fal_key() else "Missing API key"
    st.write(f"Gemini API: **{api_status}**")
    st.write(f"fal.ai API: **{fal_status}**")
    if active_project is None:
        st.write("Active project: **Legacy folders**")
    else:
        st.write(f"Active project: `{Path(active_project).name}`")
    st.write(f"Manifest: `{Path(scene_manifest).name}`")

    if st.button("Rebuild scene manifest", use_container_width=True):
        result = rebuild_manifest()
        st.cache_data.clear()
        if result.returncode == 0:
            st.success(result.stdout.strip() or "Manifest rebuilt.")
        else:
            st.error(result.stderr.strip() or result.stdout.strip())

    if st.button("Flatten existing outputs", use_container_width=True):
        result = flatten_outputs()
        if result.returncode == 0:
            st.success(result.stdout.strip() or "Outputs flattened.")
        else:
            st.error(result.stderr.strip() or result.stdout.strip())

    if st.button("Rename media outputs", use_container_width=True):
        result = rename_outputs(Path(scene_manifest), Path(image_output_dir), Path(video_output_dir))
        if result.returncode == 0:
            st.success(result.stdout.strip() or "Outputs renamed.")
        else:
            st.error(result.stderr.strip() or result.stdout.strip())

    sidebar_scenes = load_scenes(str(scene_manifest))
    manifest_aspect_ratio = detect_manifest_aspect_ratio(sidebar_scenes)
    manifest_signature = f"{Path(scene_manifest)}::{manifest_aspect_ratio}"

    st.divider()
    st.header("Filters")
    search = st.text_input("Search title / narration", "")
    output_format_options = list(FORMAT_ASPECT_RATIOS.keys())
    manifest_output_format = output_format_for_aspect(manifest_aspect_ratio)
    sync_session_default(
        "generation_output_format",
        "generation_output_format_signature",
        manifest_signature,
        manifest_output_format,
    )
    output_format = st.selectbox(
        "Output format",
        output_format_options,
        index=select_index(output_format_options, manifest_output_format),
        key="generation_output_format",
    )
    default_aspect_ratio = FORMAT_ASPECT_RATIOS[output_format]
    model = st.selectbox(
        "Image model",
        IMAGE_MODELS,
        index=0,
        help="fal.ai image generation is active. Gemini is used only for transcript-to-prompt automation.",
    )
    st.caption("fal.ai image generation is active. Gemini is used only for transcript-to-prompt automation.")
    image_aspect_options = ["16:9", "9:16", "1:1", "4:3", "3:4"]
    sync_session_default(
        "image_aspect_ratio",
        "image_aspect_ratio_signature",
        f"{manifest_signature}::{output_format}",
        default_aspect_ratio,
    )
    aspect_ratio = st.selectbox(
        "Aspect ratio",
        image_aspect_options,
        index=select_index(image_aspect_options, default_aspect_ratio),
        key="image_aspect_ratio",
    )
    copies = st.number_input("Copies per scene", min_value=1, max_value=10, value=1, step=1)
    st.divider()
    st.header("Video")
    video_model = st.selectbox("Video model", VIDEO_MODELS, index=0)
    video_aspect_options = ["16:9", "9:16"]
    sync_session_default(
        "video_aspect_ratio",
        "video_aspect_ratio_signature",
        f"{manifest_signature}::{output_format}",
        default_aspect_ratio,
    )
    video_aspect_ratio = st.selectbox(
        "Video aspect ratio",
        video_aspect_options,
        index=select_index(video_aspect_options, default_aspect_ratio),
        key="video_aspect_ratio",
    )
    video_duration = st.selectbox("Video duration (sec)", [5, 10], index=0)
    video_resolution = st.selectbox("Video resolution", ["480p", "720p", "1080p"], index=0)
    video_poll_seconds = st.number_input("Video poll interval (sec)", min_value=5, max_value=120, value=10, step=5)
    video_audio = st.checkbox("Generate video audio", value=False)
    if video_model == "fal-ai/wan-25-preview/text-to-video":
        st.caption("Wan 2.5 is the cheaper text-to-video default. It supports 5/10 sec, 480p/720p/1080p, and no generate_audio flag.")
    st.divider()
    st.header("Quota Safe Mode")
    sleep_seconds = st.number_input(
        "Delay between API calls (sec)",
        min_value=0.0,
        max_value=300.0,
        value=20.0,
        step=5.0,
        help="Higher is safer for quota/rate limits. 15-30 seconds is a calm default.",
    )
    retry_count = st.number_input("Retry count", min_value=0, max_value=10, value=2, step=1)
    retry_wait = st.number_input(
        "Retry wait (sec)",
        min_value=5.0,
        max_value=900.0,
        value=90.0,
        step=5.0,
    )
    stop_on_quota = st.checkbox("Stop on quota/rate-limit error", value=True)
    skip_existing = st.checkbox("Skip existing images", value=True)


scenes = sidebar_scenes

if not scenes:
    st.warning("No scene manifest found. Upload a transcript or click 'Rebuild scene manifest' in the sidebar.")
    st.stop()

query = search.strip().lower()
filtered = [
    item
    for item in scenes
    if not query
    or query in item["title"].lower()
    or query in item["narration_cue"].lower()
    or query in item["image_prompt"].lower()
    or query in item["video_prompt"].lower()
]

if not filtered:
    st.warning("No scenes match the current filter.")
    st.stop()

left, right = st.columns([0.38, 0.62], gap="large")

with left:
    st.subheader("Scenes")
    st.dataframe(scene_dataframe(filtered), use_container_width=True, hide_index=True, height=440)

    scene_options = {
        f"{item['scene_number']:02d} - {item['title']}": item["scene_number"]
        for item in filtered
    }
    selected_label = st.selectbox("Selected scene", list(scene_options.keys()))
    selected_number = scene_options[selected_label]
    scene = next(item for item in scenes if item["scene_number"] == selected_number)

    st.markdown("**Output folders**")
    st.code(f"Images root:\n{path_text(Path(image_output_dir))}", language="text")
    st.code(f"Videos root:\n{path_text(Path(video_output_dir))}", language="text")

with right:
    st.subheader(f"Scene {scene['scene_number']:02d}: {scene['title']}")
    meta_a, meta_b, meta_c, meta_d = st.columns(4)
    meta_a.metric("Timecode", scene["timecode"])
    meta_b.metric("Scene ID", scene["scene_id"])
    meta_c.metric("Existing images", count_scene_images(scene["scene_id"], Path(image_output_dir)))
    meta_d.metric("Existing videos", count_scene_videos(scene, Path(video_output_dir)))

    st.markdown("**Narration cue**")
    st.text_area("Narration", scene["narration_cue"], height=80, label_visibility="collapsed")

    image_prompt_path = Path(image_prompts_dir) / f"{scene['scene_id']}.txt"
    video_prompt_path = Path(video_prompts_dir) / f"{scene['scene_id']}.txt"
    scene_image_output = Path(image_output_dir)
    scene_video_output = Path(video_output_dir)
    image_name_pattern = f"{image_stem(scene, 1, 1)}.png / .jpg"
    video_name_pattern = video_filename(scene)

    tab_image, tab_video, tab_paths, tab_commands = st.tabs(
        ["Image Prompt", "Video Prompt", "Paths", "Commands"]
    )

    with tab_image:
        st.text_area("Image prompt", scene["image_prompt"], height=230)

    with tab_video:
        st.text_area("Video prompt", scene["video_prompt"], height=230)

    with tab_paths:
        st.markdown("**Prompt files**")
        st.code(path_text(image_prompt_path), language="text")
        st.code(path_text(video_prompt_path), language="text")
        st.markdown("**Expected output directories**")
        st.code(path_text(scene_image_output), language="text")
        st.code(path_text(scene_video_output), language="text")
        st.markdown("**Expected generated image filename pattern**")
        st.code(image_name_pattern, language="text")
        st.markdown("**Expected generated video filename**")
        st.code(video_name_pattern, language="text")

    with tab_commands:
        image_command = (
            f"python visual-pipeline\\scripts\\generate_fal_images.py "
            f"--scenes \"{path_text(Path(scene_manifest))}\" --out \"{path_text(Path(image_output_dir))}\" "
            f"--scene {scene['scene_number']} --copies {copies} --model {model} "
            f"--aspect-ratio {aspect_ratio} --sleep {sleep_seconds} "
            f"--retry-count {retry_count} --retry-wait {retry_wait}"
        )
        if not stop_on_quota:
            image_command += " --continue-on-quota"
        if not skip_existing:
            image_command += " --overwrite"
        video_command = (
            f"python visual-pipeline\\scripts\\generate_fal_videos.py "
            f"--scenes \"{path_text(Path(scene_manifest))}\" --out \"{path_text(Path(video_output_dir))}\" "
            f"--scene {scene['scene_number']} --model {video_model} "
            f"--aspect-ratio {video_aspect_ratio} "
            f"--duration-seconds {video_duration} --resolution {video_resolution} "
            f"--poll-seconds {video_poll_seconds}"
        )
        if video_audio:
            video_command += " --generate-audio"
        if not skip_existing:
            video_command += " --overwrite"
        st.markdown("**Generate selected scene image**")
        st.code(image_command, language="powershell")
        st.markdown("**Generate selected scene video**")
        st.code(video_command, language="powershell")

        if not has_real_fal_key():
            st.warning("Add a real FAL_AI_API_KEY to visual-pipeline/.env before running media generation.")
        else:
            if st.button("Generate image for selected scene", type="primary"):
                with st.spinner("Generating image..."):
                    result = generate_images(
                        scene["scene_number"],
                        int(copies),
                        model,
                        aspect_ratio,
                        float(sleep_seconds),
                        int(retry_count),
                        float(retry_wait),
                        not stop_on_quota,
                        not skip_existing,
                        Path(scene_manifest),
                        Path(image_output_dir),
                    )
                if result.returncode == 0:
                    st.success("Generation command finished.")
                    st.code(result.stdout or "No stdout.", language="text")
                else:
                    st.error("Generation failed.")
                    st.code(result.stderr or result.stdout, language="text")

            if st.button("Generate video for selected scene"):
                with st.spinner("Generating video with fal.ai. This can take several minutes..."):
                    result = generate_video(
                        scene["scene_number"],
                        video_model,
                        video_aspect_ratio,
                        int(video_duration),
                        video_resolution,
                        int(video_poll_seconds),
                        video_audio,
                        not skip_existing,
                        Path(scene_manifest),
                        Path(video_output_dir),
                    )
                if result.returncode == 0:
                    st.success("Video generation command finished.")
                    st.code(result.stdout or "No stdout.", language="text")
                else:
                    st.error("Video generation failed.")
                    st.code(result.stderr or result.stdout, language="text")

st.divider()
st.subheader("Batch Command")

batch_col_1, batch_col_2, batch_col_3 = st.columns(3)
with batch_col_1:
    batch_start = st.number_input("Start scene", min_value=1, max_value=len(scenes), value=1, step=1)
with batch_col_2:
    batch_end = st.number_input("End scene", min_value=1, max_value=len(scenes), value=min(5, len(scenes)), step=1)
with batch_col_3:
    batch_copies = st.number_input("Batch copies", min_value=1, max_value=10, value=1, step=1)

batch_command = (
    f"python visual-pipeline\\scripts\\generate_fal_images.py "
    f"--scenes \"{path_text(Path(scene_manifest))}\" --out \"{path_text(Path(image_output_dir))}\" "
    f"--start {batch_start} --end {batch_end} --copies {batch_copies} --model {model} "
    f"--aspect-ratio {aspect_ratio} --sleep {sleep_seconds} "
    f"--retry-count {retry_count} --retry-wait {retry_wait}"
)
if not stop_on_quota:
    batch_command += " --continue-on-quota"
if not skip_existing:
    batch_command += " --overwrite"
st.code(batch_command, language="powershell")

selected_count = int(batch_end) - int(batch_start) + 1
estimated_seconds = max(0, selected_count * int(batch_copies) - 1) * float(sleep_seconds)
st.caption(f"Estimated minimum wait time from delay setting: about {estimated_seconds / 60:.1f} minutes.")

if selected_count > 10 and sleep_seconds < 15:
    st.warning("For larger batches, use at least 15-30 seconds delay to reduce quota/rate-limit risk.")

if has_real_fal_key():
    if st.button("Generate image batch"):
        with st.spinner("Generating batch..."):
            result = generate_range(
                int(batch_start),
                int(batch_end),
                int(batch_copies),
                model,
                aspect_ratio,
                float(sleep_seconds),
                int(retry_count),
                float(retry_wait),
                not stop_on_quota,
                not skip_existing,
                Path(scene_manifest),
                Path(image_output_dir),
            )
        if result.returncode == 0:
            st.success("Batch generation command finished.")
            st.code(result.stdout or "No stdout.", language="text")
        else:
            st.error("Batch generation failed.")
            st.code(result.stderr or result.stdout, language="text")

st.divider()
st.subheader("Video Batch Command")
video_batch_command = (
    f"python visual-pipeline\\scripts\\generate_fal_videos.py "
    f"--scenes \"{path_text(Path(scene_manifest))}\" --out \"{path_text(Path(video_output_dir))}\" "
    f"--start {batch_start} --end {batch_end} --model {video_model} "
    f"--aspect-ratio {video_aspect_ratio} "
    f"--duration-seconds {video_duration} --resolution {video_resolution} "
    f"--poll-seconds {video_poll_seconds}"
)
if video_audio:
    video_batch_command += " --generate-audio"
if not skip_existing:
    video_batch_command += " --overwrite"
st.code(video_batch_command, language="powershell")
st.warning("fal.ai video generation can be expensive. Start with one scene before running a video batch.")

if has_real_fal_key():
    if st.button("Generate video batch"):
        with st.spinner("Generating video batch. This can take a long time..."):
            result = generate_video_range(
                int(batch_start),
                int(batch_end),
                video_model,
                video_aspect_ratio,
                int(video_duration),
                video_resolution,
                int(video_poll_seconds),
                video_audio,
                not skip_existing,
                Path(scene_manifest),
                Path(video_output_dir),
            )
        if result.returncode == 0:
            st.success("Video batch command finished.")
            st.code(result.stdout or "No stdout.", language="text")
        else:
            st.error("Video batch failed.")
            st.code(result.stderr or result.stdout, language="text")

st.divider()
st.subheader("Final Narrated Render")

if active_project is None:
    st.warning("Final render needs an active project folder. Build scene prompts from a transcript first.")
else:
    project_dir = Path(active_project)
    render_col_1, render_col_2, render_col_3, render_col_4 = st.columns(4)
    with render_col_1:
        final_size_options = ["16:9", "9:16", "1:1"]
        default_final_size = manifest_aspect_ratio if manifest_aspect_ratio in final_size_options else "16:9"
        sync_session_default(
            "final_video_size",
            "final_video_size_signature",
            manifest_signature,
            default_final_size,
        )
        final_size = st.selectbox(
            "Final video size",
            final_size_options,
            index=select_index(final_size_options, default_final_size),
            key="final_video_size",
        )
    with render_col_2:
        final_motion_label = st.selectbox("Photo motion", ["Ken Burns motion", "Still photos"], index=0)
    with render_col_3:
        final_preset = st.selectbox("Render speed", ["veryfast", "medium", "slow"], index=0)
    with render_col_4:
        final_crf = st.number_input("Quality CRF", min_value=16, max_value=28, value=20, step=1)

    final_motion = "ken-burns" if final_motion_label == "Ken Burns motion" else "none"
    final_audio_path: Path | None = None
    uploaded_voice = None
    voice_source = st.radio(
        "Voice-over source",
        ["Local voice", "Existing project voice", "Upload audio"],
        horizontal=True,
        key="voice_over_source",
    )
    if voice_source == "Upload audio":
        uploaded_voice = st.file_uploader(
            "Upload voice-over audio",
            type=sorted(ext.lstrip(".") for ext in AUDIO_EXTENSIONS),
            key="uploaded_voice_over",
        )
    elif voice_source == "Existing project voice":
        voice_files = project_voice_files(project_dir)
        if voice_files:
            selected_voice_label = st.selectbox(
                "Project voice file",
                [voice_label(path, project_dir) for path in voice_files],
            )
            final_audio_path = voice_files[
                [voice_label(path, project_dir) for path in voice_files].index(selected_voice_label)
            ]
            st.audio(str(final_audio_path))
        else:
            st.info("No audio files found in this project's voices folder yet.")
    else:
        st.caption(
            "Local voice writes a WAV into this project's voices folder. Windows SAPI is lightweight; "
            "Chatterbox Turbo is higher quality but needs enough RAM/pagefile to load the model."
        )
        local_engine_label = st.selectbox("Local engine", ["Windows SAPI", "Chatterbox Turbo"], index=0)
        local_engine = "sapi" if local_engine_label == "Windows SAPI" else "turbo"
        reference_path = None
        uploaded_reference_voice = None
        sapi_voice = ""
        sapi_rate = 0
        sapi_volume = 100
        if local_engine == "turbo":
            st.code("visual-pipeline\\scripts\\setup_local_voice.ps1", language="powershell")
            reference_presets = voice_reference_files(project_dir)
            reference_source_options = ["Default built-in voice"]
            if reference_presets:
                reference_source_options.append("Reference preset")
            reference_source_options.append("Upload reference")
            reference_source = st.radio("Reference voice", reference_source_options, horizontal=True)
            if reference_source == "Reference preset":
                reference_labels = [label for label, _path in reference_presets]
                selected_reference_label = st.selectbox("Voice preset", reference_labels)
                reference_path = dict(reference_presets)[selected_reference_label]
                st.audio(str(reference_path))
            elif reference_source == "Upload reference":
                uploaded_reference_voice = st.file_uploader(
                    "Reference voice clip",
                    type=sorted(ext.lstrip(".") for ext in AUDIO_EXTENSIONS),
                    key="chatterbox_reference_voice",
                )
        chatterbox_col_1, chatterbox_col_2, chatterbox_col_3, chatterbox_col_4 = st.columns(4)
        with chatterbox_col_1:
            if local_engine == "turbo":
                chatterbox_device = st.selectbox("Device", ["auto", "cuda", "cpu", "mps"], index=0)
            else:
                sapi_voice_label = st.selectbox(
                    "Voice",
                    ["Microsoft Zira Desktop", "Microsoft David Desktop", "System default"],
                    index=0,
                )
                sapi_voice = "" if sapi_voice_label == "System default" else sapi_voice_label
                chatterbox_device = "cpu"
        with chatterbox_col_2:
            if local_engine == "turbo":
                chatterbox_tag_label = st.selectbox("Expression tags", ["Manual only", "Light auto pass"], index=0)
            else:
                sapi_rate = st.slider("Speech rate", -10, 10, 0, 1)
                chatterbox_tag_label = "Manual only"
        with chatterbox_col_3:
            if local_engine == "turbo":
                chatterbox_chunk_chars = st.number_input(
                    "Chunk size",
                    min_value=120,
                    max_value=700,
                    value=280,
                    step=20,
                )
            else:
                sapi_volume = st.slider("Volume", 0, 100, 100, 1)
                chatterbox_chunk_chars = 280
        with chatterbox_col_4:
            chatterbox_seed_value = st.number_input(
                "Seed",
                min_value=0,
                max_value=999999,
                value=0,
                step=1,
            )

        chatterbox_temperature = 0.80
        chatterbox_top_p = 0.95
        chatterbox_repetition_penalty = 1.20
        if local_engine == "turbo":
            tuning_col_1, tuning_col_2, tuning_col_3, tuning_col_4 = st.columns(4)
            with tuning_col_1:
                chatterbox_temperature = st.slider("Temperature", 0.20, 1.40, 0.80, 0.05)
            with tuning_col_2:
                chatterbox_top_p = st.slider("Top P", 0.50, 1.00, 0.95, 0.01)
            with tuning_col_3:
                chatterbox_repetition_penalty = st.slider("Repetition penalty", 1.00, 2.00, 1.20, 0.05)
            with tuning_col_4:
                chatterbox_overwrite = st.checkbox("Overwrite WAV", value=True)
        else:
            chatterbox_overwrite = st.checkbox("Overwrite WAV", value=True)

        default_voice_name = "local_sapi_voice.wav" if local_engine == "sapi" else "chatterbox_voice.wav"
        chatterbox_output_name = ensure_wav_name(
            st.text_input("Generated WAV filename", value=default_voice_name),
            default_voice_name,
        )
        chatterbox_output_path = project_dir / "voices" / chatterbox_output_name
        if chatterbox_output_path.exists():
            final_audio_path = chatterbox_output_path
            st.audio(str(final_audio_path))

        chatterbox_command = (
            f"python visual-pipeline\\scripts\\generate_chatterbox_voice.py "
            f"--project \"{path_text(project_dir)}\" --engine {local_engine} "
            f"--out \"{path_text(chatterbox_output_path)}\""
        )
        if local_engine == "turbo":
            chatterbox_command += (
                f" --device {chatterbox_device} "
                f"--tag-pass {'light' if chatterbox_tag_label == 'Light auto pass' else 'none'} "
                f"--chunk-chars {int(chatterbox_chunk_chars)}"
            )
            if reference_path is not None:
                chatterbox_command += f" --audio-prompt \"{path_text(reference_path)}\""
            elif uploaded_reference_voice is not None:
                chatterbox_command += " --audio-prompt \"<uploaded reference voice>\""
        else:
            if sapi_voice:
                chatterbox_command += f" --sapi-voice \"{sapi_voice}\""
            chatterbox_command += f" --sapi-rate {int(sapi_rate)} --sapi-volume {int(sapi_volume)}"
        if chatterbox_seed_value > 0:
            chatterbox_command += f" --seed {int(chatterbox_seed_value)}"
        st.code(chatterbox_command, language="powershell")

        if st.button("Generate local voice"):
            if chatterbox_output_path.exists() and not chatterbox_overwrite:
                st.error("Generated WAV already exists. Enable overwrite or choose another filename.")
            else:
                selected_reference_path = reference_path
                if uploaded_reference_voice is not None:
                    selected_reference_path = save_uploaded_voice_reference(project_dir, uploaded_reference_voice)
                spinner_text = (
                    "Generating Chatterbox voice-over. First run can download the model..."
                    if local_engine == "turbo"
                    else "Generating local Windows voice-over..."
                )
                with st.spinner(spinner_text):
                    result = generate_chatterbox_voice(
                        project_dir,
                        chatterbox_output_path,
                        local_engine,
                        selected_reference_path,
                        chatterbox_device,
                        "light" if chatterbox_tag_label == "Light auto pass" else "none",
                        int(chatterbox_chunk_chars),
                        float(chatterbox_temperature),
                        float(chatterbox_top_p),
                        float(chatterbox_repetition_penalty),
                        int(chatterbox_seed_value) if chatterbox_seed_value > 0 else None,
                        sapi_voice,
                        int(sapi_rate),
                        int(sapi_volume),
                    )
                if result.returncode == 0:
                    st.success("Local voice-over generated.")
                    final_audio_path = chatterbox_output_path
                    st.session_state["final_audio_path"] = str(chatterbox_output_path)
                    st.audio(str(chatterbox_output_path))
                    st.code(result.stdout or "No stdout.", language="text")
                else:
                    st.error("Local voice generation failed.")
                    st.code(result.stderr or result.stdout, language="text")

        session_audio_path = st.session_state.get("final_audio_path")
        if final_audio_path is None and session_audio_path:
            candidate_audio_path = Path(session_audio_path)
            if candidate_audio_path.exists():
                try:
                    candidate_audio_path.relative_to(project_dir)
                    final_audio_path = candidate_audio_path
                except ValueError:
                    pass

    if voice_source != "Upload audio" and final_audio_path is None:
        session_audio_path = st.session_state.get("final_audio_path")
        if session_audio_path:
            candidate_audio_path = Path(session_audio_path)
            if candidate_audio_path.exists():
                try:
                    candidate_audio_path.relative_to(project_dir)
                    final_audio_path = candidate_audio_path
                except ValueError:
                    pass

    available_mascots = mascot_files()
    mascot_col_1, mascot_col_2, mascot_col_3, mascot_col_4 = st.columns(4)
    with mascot_col_1:
        final_use_mascot = st.checkbox(
            "Add mascot narrator",
            value=bool(available_mascots),
            disabled=not bool(available_mascots),
        )
    pose_options = ["Auto by scene"] + [path.name for path in available_mascots]
    with mascot_col_2:
        final_mascot_pose = st.selectbox(
            "Mascot pose",
            pose_options or ["Auto by scene"],
            disabled=not final_use_mascot,
        )
    position_options = {
        "Auto": "auto",
        "Bottom right": "bottom-right",
        "Bottom left": "bottom-left",
        "Bottom center": "bottom-center",
    }
    with mascot_col_3:
        final_mascot_position_label = st.selectbox(
            "Mascot position",
            list(position_options.keys()),
            disabled=not final_use_mascot,
        )
    with mascot_col_4:
        final_mascot_height_ratio = st.slider(
            "Mascot size",
            min_value=0.20,
            max_value=0.60,
            value=0.30 if final_size == "9:16" else 0.42,
            step=0.01,
            disabled=not final_use_mascot,
        )

    final_mascot_position = position_options[final_mascot_position_label]
    final_mascot_mode = "off"
    final_mascot_file = None
    if final_use_mascot and available_mascots:
        if final_mascot_pose == "Auto by scene":
            final_mascot_mode = "auto"
        else:
            final_mascot_mode = "single"
            final_mascot_file = MASCOT_DIR / final_mascot_pose

    caption_col_1, caption_col_2, caption_col_3, caption_col_4 = st.columns(4)
    with caption_col_1:
        final_use_captions = st.checkbox("Add synced captions", value=True)
    caption_mode_options = {
        "Word by word": "word",
        "Short phrases": "phrase",
    }
    with caption_col_2:
        final_caption_mode_label = st.selectbox(
            "Caption rhythm",
            list(caption_mode_options.keys()),
            disabled=not final_use_captions,
        )
    caption_position_options = {
        "Top": "top",
        "Center": "center",
        "Bottom": "bottom",
    }
    with caption_col_3:
        final_caption_position_label = st.selectbox(
            "Caption position",
            list(caption_position_options.keys()),
            disabled=not final_use_captions,
        )
    with caption_col_4:
        final_caption_words = st.number_input(
            "Words per phrase",
            min_value=1,
            max_value=4,
            value=2,
            step=1,
            disabled=(not final_use_captions) or final_caption_mode_label == "Word by word",
        )

    final_captions_mode = caption_mode_options[final_caption_mode_label] if final_use_captions else "none"
    final_caption_position = caption_position_options[final_caption_position_label]

    default_output_stem = "final_image_audio_motion" if final_motion == "ken-burns" else "final_image_audio"
    if final_mascot_mode != "off":
        default_output_stem += "_mascot"
    if final_captions_mode != "none":
        default_output_stem += "_captions"
    default_output_name = f"{default_output_stem}.mp4"

    render_col_5, render_col_6 = st.columns([0.7, 0.3])
    with render_col_5:
        final_output_name = st.text_input("Output MP4 filename", value=default_output_name)
    with render_col_6:
        final_overwrite = st.checkbox("Overwrite output", value=True)

    safe_output_name = Path(final_output_name.strip() or default_output_name).name
    if Path(safe_output_name).suffix.lower() != ".mp4":
        safe_output_name = f"{Path(safe_output_name).stem}.mp4"
    final_output_path = Path(video_output_dir) / safe_output_name

    missing_image_scenes = [
        item["scene_number"]
        for item in scenes
        if count_scene_images(item["scene_id"], Path(image_output_dir)) == 0
    ]
    if missing_image_scenes:
        preview = ", ".join(f"{number:02d}" for number in missing_image_scenes[:12])
        suffix = "..." if len(missing_image_scenes) > 12 else ""
        st.warning(f"Missing images for scene(s): {preview}{suffix}")

    command_audio_path = path_text(final_audio_path) if final_audio_path is not None else "<uploaded/generated audio>"
    final_command = (
        f"python visual-pipeline\\scripts\\compose_image_audio_video.py "
        f"--project \"{path_text(project_dir)}\" --audio \"{command_audio_path}\" "
        f"--out \"{path_text(final_output_path)}\" --size {final_size} "
        f"--motion {final_motion} --preset {final_preset} --crf {int(final_crf)}"
    )
    if final_mascot_mode == "auto":
        final_command += f" --mascot-dir \"{path_text(MASCOT_DIR)}\""
    elif final_mascot_mode == "single" and final_mascot_file is not None:
        final_command += f" --mascot \"{path_text(final_mascot_file)}\""
    if final_mascot_mode != "off":
        final_command += (
            f" --mascot-position {final_mascot_position}"
            f" --mascot-height-ratio {final_mascot_height_ratio:.2f}"
            " --mascot-motion ken-burns"
        )
    if final_captions_mode != "none":
        final_command += (
            f" --captions {final_captions_mode}"
            f" --caption-position {final_caption_position}"
            f" --caption-words {int(final_caption_words)}"
        )
    if final_overwrite:
        final_command += " --overwrite"
    st.code(final_command, language="powershell")

    if st.button("Render final video", type="primary"):
        saved_audio_path = final_audio_path
        if voice_source == "Upload audio" and uploaded_voice is not None:
            saved_audio_path = save_uploaded_voice(project_dir, uploaded_voice)

        if saved_audio_path is None:
            st.error("Choose, upload, or generate a voice-over audio file first.")
        elif missing_image_scenes:
            st.error("Generate missing scene images before final render.")
        else:
            with st.spinner("Rendering final narrated video. This can take several minutes..."):
                result = compose_final_video(
                    project_dir,
                    saved_audio_path,
                    final_output_path,
                    final_size,
                    final_motion,
                    final_overwrite,
                    final_preset,
                    int(final_crf),
                    final_mascot_mode,
                    final_mascot_file,
                    final_mascot_position,
                    float(final_mascot_height_ratio),
                    final_captions_mode,
                    final_caption_position,
                    int(final_caption_words),
                )
            if result.returncode == 0:
                st.success("Final video rendered.")
                st.code(path_text(final_output_path), language="text")
                st.video(str(final_output_path))
                st.code(result.stdout or "No stdout.", language="text")
            else:
                st.error("Final render failed.")
                st.code(result.stderr or result.stdout, language="text")
