import re
import shutil
from pathlib import Path


OUTPUT_DIR = Path("visual-pipeline/outputs/gemini-images")
SCENE_DIR_RE = re.compile(r"scene_(\d{2})_(.+)")
ATTEMPT_RE = re.compile(r"attempt_(\d{2})_(\d{2})\.png$", re.IGNORECASE)


def main() -> None:
    if not OUTPUT_DIR.exists():
        print(f"Output directory does not exist: {OUTPUT_DIR}")
        return

    moved = 0
    moved_meta = 0
    removed_dirs = 0
    for scene_dir in sorted(OUTPUT_DIR.iterdir()):
        if not scene_dir.is_dir():
            continue
        match = SCENE_DIR_RE.match(scene_dir.name)
        if not match:
            continue

        scene_number = match.group(1)
        scene_slug = match.group(2)

        prompt_path = scene_dir / "prompt.json"
        if prompt_path.exists():
            prompt_target = OUTPUT_DIR / f"{scene_number}_{scene_slug}_prompt.json"
            if not prompt_target.exists():
                shutil.move(str(prompt_path), str(prompt_target))
                moved_meta += 1
                print(f"Moved {prompt_path} -> {prompt_target}")

        for image_path in sorted(scene_dir.glob("*.png")):
            attempt_match = ATTEMPT_RE.search(image_path.name)
            if attempt_match:
                attempt = attempt_match.group(1)
                index = attempt_match.group(2)
            else:
                attempt = "01"
                index = f"{moved + 1:02d}"

            target = OUTPUT_DIR / f"{scene_number}_{scene_slug}_attempt_{attempt}_{index}.png"
            if target.exists():
                print(f"Keeping existing flat image: {target}")
                continue
            shutil.move(str(image_path), str(target))
            moved += 1
            print(f"Moved {image_path} -> {target}")

        try:
            if not any(scene_dir.iterdir()):
                scene_dir.rmdir()
                removed_dirs += 1
                print(f"Removed empty directory: {scene_dir}")
        except OSError:
            pass

    print(f"Flatten complete. Moved {moved} image(s), {moved_meta} metadata file(s), removed {removed_dirs} folder(s).")


if __name__ == "__main__":
    main()
