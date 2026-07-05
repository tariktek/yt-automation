from pathlib import Path

from env_utils import load_dotenv


PLACEHOLDERS = {
    "",
    "buraya_google_api_key",
    "your_google_ai_studio_or_gemini_api_key_here",
}


def main() -> None:
    try:
        from google import genai  # noqa: F401
    except ImportError:
        raise SystemExit("google-genai is missing. Run: python -m pip install -r visual-pipeline/requirements.txt")

    load_dotenv()

    import os

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key in PLACEHOLDERS:
        raise SystemExit(
            "Google pipeline dependencies are installed, but GEMINI_API_KEY is not set yet.\n"
            "Open visual-pipeline/.env and replace buraya_google_api_key with your real key.\n"
            "API key page: https://aistudio.google.com/app/apikey"
        )

    manifest = Path("visual-pipeline/scenes/nvidia-scenes.json")
    if not manifest.exists():
        raise SystemExit("Scene manifest missing. Run: python visual-pipeline/scripts/extract_scene_prompts.py")

    print("Google image pipeline is ready.")


if __name__ == "__main__":
    main()
