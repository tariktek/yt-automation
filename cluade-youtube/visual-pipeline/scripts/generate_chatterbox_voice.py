import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
import wave
from datetime import datetime
from pathlib import Path

from media_naming import slugify


APP_DIR = Path(__file__).resolve().parents[1]
VENDOR_DIR = APP_DIR / ".vendor"
PROJECTS_DIR = APP_DIR / "projects"
ACTIVE_PROJECT_FILE = PROJECTS_DIR / "active_project.txt"
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}
DEFAULT_CHUNK_CHARS = 280
SUPPORTED_TURBO_TAGS = {
    "clear throat",
    "sigh",
    "shush",
    "cough",
    "groan",
    "sniff",
    "gasp",
    "chuckle",
    "laugh",
}
TAG_PATTERN = re.compile(
    r"\[(clear throat|sigh|shush|cough|groan|sniff|gasp|chuckle|laugh)\]",
    re.IGNORECASE,
)
TAG_RULES = [
    (
        "[chuckle]",
        re.compile(r"\b(funny|joke|meme|absurd|ridiculous|wildly|strangely)\b", re.IGNORECASE),
    ),
    (
        "[gasp]",
        re.compile(r"\b(shock|shocked|surprise|suddenly|unexpected|unbelievable|disaster|crisis)\b", re.IGNORECASE),
    ),
    (
        "[sigh]",
        re.compile(r"\b(failed|failure|lost|alone|exhausted|struggle|bankrupt|desperate)\b", re.IGNORECASE),
    ),
]


if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))

os.environ.setdefault("HF_HOME", str(APP_DIR / ".hf-cache"))
os.environ.setdefault("HF_HUB_CACHE", str(APP_DIR / ".hf-cache" / "hub"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")

warnings.filterwarnings(
    "ignore",
    message=r"pkg_resources is deprecated as an API.*",
    category=UserWarning,
)


def default_project_dir() -> Path:
    if not ACTIVE_PROJECT_FILE.exists():
        raise SystemExit("No active project found. Build scene prompts first or pass --project.")
    saved_name = ACTIVE_PROJECT_FILE.read_text(encoding="utf-8").strip()
    if not saved_name:
        raise SystemExit("Active project file is empty. Pass --project explicitly.")
    saved_path = Path(saved_name)
    project = saved_path if saved_path.is_absolute() else PROJECTS_DIR / saved_path
    if not project.exists():
        raise SystemExit(f"Active project folder not found: {project}")
    return project


def read_plain_transcript(path: Path) -> str:
    if not path.exists():
        raise SystemExit(f"Transcript not found: {path}")
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise SystemExit(f"Transcript is empty: {path}")

    lines: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper() == "WEBVTT":
            continue
        if re.fullmatch(r"\d+", line):
            continue
        if "-->" in line:
            continue
        lines.append(line)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]

    pieces: list[str] = []
    current = ""
    for part in re.split(r"(?<=[,;:])\s+", sentence):
        if not current:
            current = part
        elif len(current) + 1 + len(part) <= max_chars:
            current = f"{current} {part}"
        else:
            pieces.append(current.strip())
            current = part
    if current:
        pieces.append(current.strip())

    final: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            final.append(piece)
            continue
        words = piece.split()
        current_words: list[str] = []
        current_len = 0
        for word in words:
            next_len = current_len + len(word) + (1 if current_words else 0)
            if current_words and next_len > max_chars:
                final.append(" ".join(current_words))
                current_words = [word]
                current_len = len(word)
            else:
                current_words.append(word)
                current_len = next_len
        if current_words:
            final.append(" ".join(current_words))
    return final


def chunk_text(text: str, max_chars: int) -> list[str]:
    max_chars = max(80, max_chars)
    units: list[str] = []
    for sentence in split_sentences(text):
        units.extend(split_long_sentence(sentence, max_chars))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= max_chars:
            current = f"{current} {unit}"
        else:
            chunks.append(current.strip())
            current = unit
    if current:
        chunks.append(current.strip())
    return chunks


def apply_tag_pass(text: str, mode: str, max_tags: int) -> str:
    if mode == "none":
        return text

    tagged: list[str] = []
    inserted = 0
    for sentence in split_sentences(text):
        if inserted >= max_tags or TAG_PATTERN.search(sentence[:40]):
            tagged.append(sentence)
            continue
        chosen_tag = ""
        for tag, pattern in TAG_RULES:
            if pattern.search(sentence):
                chosen_tag = tag
                break
        if chosen_tag:
            tagged.append(f"{chosen_tag} {sentence}")
            inserted += 1
        else:
            tagged.append(sentence)
    return " ".join(tagged)


def default_output_path(project: Path, engine: str, create_dir: bool = True) -> Path:
    voice_dir = project / "voices"
    if create_dir:
        voice_dir.mkdir(parents=True, exist_ok=True)
    stem = slugify(f"chatterbox-{engine}", max_length=80)
    return voice_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{stem}.wav"


def resolve_device(preferred: str) -> str:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed. Install Chatterbox first:\n"
            "python -m pip install chatterbox-tts"
        ) from exc

    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def verify_perth_watermarker() -> None:
    try:
        import perth
    except ImportError as exc:
        raise SystemExit(
            "resemble-perth is not installed. Install Chatterbox first:\n"
            "python -m pip install --target visual-pipeline\\.vendor chatterbox-tts"
        ) from exc

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        raise SystemExit(
            "Perth watermark backend did not load. On Windows this usually needs:\n"
            "python -m pip install --target visual-pipeline\\.vendor onnxruntime \"setuptools<81\""
        )


def load_turbo_model(device: str):
    verify_perth_watermarker()
    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS
    except ImportError as exc:
        raise SystemExit(
            "Could not import Chatterbox Turbo from visual-pipeline\\.vendor.\n"
            f"Actual import error: {exc}\n"
            "Install or repair it with:\n"
            "python -m pip install --target visual-pipeline\\.vendor chatterbox-tts"
        ) from exc
    try:
        return ChatterboxTurboTTS.from_pretrained(device=device)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1455 or "paging file" in str(exc).lower() or "disk belle" in str(exc).lower():
            raise SystemExit(
                "Chatterbox Turbo could not load because Windows virtual memory/pagefile is too small.\n"
                "Use the lightweight local fallback now:\n"
                "python visual-pipeline\\scripts\\generate_chatterbox_voice.py --engine sapi\n"
                "Or increase Windows Virtual Memory/Pagefile, close other apps, then retry --engine turbo."
            ) from exc
        raise


def load_standard_model(device: str):
    verify_perth_watermarker()
    try:
        from chatterbox.tts import ChatterboxTTS
    except ImportError as exc:
        raise SystemExit(
            "Could not import Chatterbox from visual-pipeline\\.vendor.\n"
            f"Actual import error: {exc}\n"
            "Install or repair it with:\n"
            "python -m pip install --target visual-pipeline\\.vendor chatterbox-tts"
        ) from exc
    try:
        return ChatterboxTTS.from_pretrained(device=device)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1455 or "paging file" in str(exc).lower() or "disk belle" in str(exc).lower():
            raise SystemExit(
                "Chatterbox standard could not load because Windows virtual memory/pagefile is too small.\n"
                "Use the lightweight local fallback now:\n"
                "python visual-pipeline\\scripts\\generate_chatterbox_voice.py --engine sapi\n"
                "Or increase Windows Virtual Memory/Pagefile, close other apps, then retry --engine standard."
            ) from exc
        raise


def normalize_wav_tensor(wav):
    import torch

    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav.detach().cpu().to(torch.float32)


def generate_audio(args: argparse.Namespace, chunks: list[str], output_path: Path, device: str) -> int:
    import torch
    import torchaudio as ta

    audio_prompt_path = args.audio_prompt
    if audio_prompt_path and not audio_prompt_path.exists():
        raise SystemExit(f"Reference voice clip not found: {audio_prompt_path}")

    if args.engine == "turbo":
        print(f"Loading Chatterbox Turbo on {device}...", flush=True)
        model = load_turbo_model(device)
        if audio_prompt_path:
            print(f"Preparing reference voice: {audio_prompt_path}", flush=True)
            model.prepare_conditionals(str(audio_prompt_path), norm_loudness=not args.no_norm_loudness)
    else:
        print(f"Loading Chatterbox standard on {device}...", flush=True)
        model = load_standard_model(device)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    wav_parts = []
    silence = torch.zeros(1, int(model.sr * args.pause_ms / 1000.0), dtype=torch.float32)
    for index, chunk in enumerate(chunks, start=1):
        print(f"Generating chunk {index}/{len(chunks)} ({len(chunk)} chars)", flush=True)
        if args.engine == "turbo":
            wav = model.generate(
                chunk,
                repetition_penalty=args.repetition_penalty,
                top_p=args.top_p,
                top_k=args.top_k,
                temperature=args.temperature,
            )
        else:
            wav = model.generate(
                chunk,
                audio_prompt_path=str(audio_prompt_path) if audio_prompt_path else None,
                exaggeration=args.exaggeration,
                cfg_weight=args.cfg_weight,
                temperature=args.temperature,
            )
        wav_parts.append(normalize_wav_tensor(wav))
        if index < len(chunks) and silence.numel() > 0:
            wav_parts.append(silence)

    full_wav = torch.cat(wav_parts, dim=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing WAV: {output_path}", flush=True)
    ta.save(str(output_path), full_wav, model.sr)
    return int(full_wav.shape[1] / model.sr)


def strip_spoken_tags(text: str) -> str:
    return re.sub(r"\s+", " ", TAG_PATTERN.sub("", text)).strip()


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav_file:
        frame_count = wav_file.getnframes()
        frame_rate = wav_file.getframerate()
    return frame_count / frame_rate if frame_rate else 0.0


def generate_sapi_audio(args: argparse.Namespace, text: str, output_path: Path) -> float:
    if sys.platform != "win32":
        raise SystemExit("Windows SAPI voice generation is only available on Windows.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    speakable_text = strip_spoken_tags(text)
    if not speakable_text:
        raise SystemExit("No speakable transcript text found after removing voice tags.")

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as text_file:
        text_file.write(speakable_text)
        text_path = Path(text_file.name)

    powershell_script = r"""
param(
    [string]$textPath,
    [string]$outputPath,
    [string]$voiceName,
    [int]$rate,
    [int]$volume
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$text = Get-Content -Raw -Encoding UTF8 -LiteralPath $textPath
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    if ($voiceName) {
        $synth.SelectVoice($voiceName)
    }
    $synth.Rate = $rate
    $synth.Volume = $volume
    $synth.SetOutputToWaveFile($outputPath)
    $synth.Speak($text) | Out-Null
}
finally {
    $synth.Dispose()
}
"""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".ps1", delete=False) as script_file:
        script_file.write(powershell_script)
        script_path = Path(script_file.name)

    try:
        print(f"Generating Windows SAPI voice: {output_path}", flush=True)
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_path),
                str(text_path),
                str(output_path),
                args.sapi_voice or "",
                str(args.sapi_rate),
                str(args.sapi_volume),
            ],
            capture_output=True,
            text=True,
        )
    finally:
        try:
            text_path.unlink()
        except OSError:
            pass
        try:
            script_path.unlink()
        except OSError:
            pass

    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or result.stdout.strip() or "Windows SAPI generation failed.")
    return wav_duration_seconds(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a project voice-over with local Chatterbox TTS.")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--engine", choices=["turbo", "standard", "sapi"], default="turbo")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--audio-prompt", type=Path, help="Optional 5s+ reference voice clip for voice cloning.")
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument("--pause-ms", type=int, default=180)
    parser.add_argument("--tag-pass", choices=["none", "light"], default="none")
    parser.add_argument("--max-tags", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--exaggeration", type=float, default=0.5)
    parser.add_argument("--cfg-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-norm-loudness", action="store_true")
    parser.add_argument("--sapi-voice", default="", help="Optional installed Windows voice name, e.g. Microsoft Zira Desktop.")
    parser.add_argument("--sapi-rate", type=int, default=0, help="Windows SAPI speech rate from -10 to 10.")
    parser.add_argument("--sapi-volume", type=int, default=100, help="Windows SAPI volume from 0 to 100.")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    project = args.project or default_project_dir()
    transcript_path = args.transcript or project / "transcript" / "source-transcript.txt"
    output_path = args.out or default_output_path(project, args.engine, create_dir=not args.dry_run)

    text = read_plain_transcript(transcript_path)
    text = apply_tag_pass(text, args.tag_pass, max(0, args.max_tags))
    chunks = chunk_text(text, args.chunk_chars)
    if not chunks:
        raise SystemExit("No speakable transcript text found.")

    device = "windows-sapi" if args.engine == "sapi" else (args.device if args.dry_run else resolve_device(args.device))
    print(f"Project: {project}")
    print(f"Transcript: {transcript_path}")
    print(f"Engine: {'windows-sapi' if args.engine == 'sapi' else f'chatterbox-{args.engine}'}")
    print(f"Device: {device}")
    print(f"Chunks: {len(chunks)}")
    print(f"Output: {output_path}")
    if args.audio_prompt:
        print(f"Reference voice: {args.audio_prompt}")
    if args.engine == "sapi" and args.sapi_voice:
        print(f"SAPI voice: {args.sapi_voice}")
    if args.tag_pass != "none":
        print(f"Tag pass: {args.tag_pass}; supported Turbo tags: {', '.join(sorted(SUPPORTED_TURBO_TAGS))}")
    sys.stdout.flush()

    if args.dry_run:
        return

    if args.engine == "sapi":
        duration_seconds = generate_sapi_audio(args, text, output_path)
    else:
        duration_seconds = generate_audio(args, chunks, output_path, device)
    metadata = {
        "engine": "windows-sapi" if args.engine == "sapi" else f"chatterbox-{args.engine}",
        "project": str(project),
        "transcript": str(transcript_path),
        "output": str(output_path),
        "audio_prompt": str(args.audio_prompt) if args.audio_prompt else None,
        "device": device,
        "chunk_chars": args.chunk_chars,
        "chunks": len(chunks),
        "pause_ms": args.pause_ms,
        "tag_pass": args.tag_pass,
        "sapi_voice": args.sapi_voice if args.engine == "sapi" else None,
        "sapi_rate": args.sapi_rate if args.engine == "sapi" else None,
        "sapi_volume": args.sapi_volume if args.engine == "sapi" else None,
        "voice_source": "local-sapi" if args.engine == "sapi" else "local-chatterbox",
        "duration_seconds_estimate": duration_seconds,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Done: {output_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted.")
