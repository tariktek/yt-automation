import os
from pathlib import Path


def load_dotenv(path: Path = Path("visual-pipeline/.env")) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_gemini_api_key() -> str:
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    placeholders = {
        "",
        "buraya_google_api_key",
        "your_google_ai_studio_or_gemini_api_key_here",
    }
    if not key or key.strip() in placeholders:
        raise SystemExit(
            "Missing GEMINI_API_KEY. Copy visual-pipeline/.env.example to visual-pipeline/.env "
            "and add your key."
        )
    return key


def get_fal_api_key() -> str:
    load_dotenv()
    key = os.environ.get("FAL_KEY") or os.environ.get("FAL_AI_API_KEY")
    placeholders = {
        "",
        "buraya_fal_api_key",
        "your_fal_api_key_here",
    }
    if not key or key.strip() in placeholders:
        raise SystemExit(
            "Missing FAL_AI_API_KEY or FAL_KEY. Add your fal.ai key to visual-pipeline/.env."
        )
    os.environ["FAL_KEY"] = key.strip()
    return key.strip()
