import argparse
import json
import urllib.error
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether ComfyUI is reachable.")
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    args = parser.parse_args()

    url = f"{args.server.rstrip('/')}/system_stats"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise SystemExit(
            f"ComfyUI is not reachable at {args.server}.\n"
            "Start ComfyUI first, then run this check again.\n"
            f"Original error: {exc}"
        ) from exc

    print(f"ComfyUI is reachable: {args.server}")
    devices = data.get("devices", [])
    if devices:
        for device in devices:
            name = device.get("name", "unknown device")
            vram_total = device.get("vram_total")
            vram_free = device.get("vram_free")
            print(f"- {name} | VRAM total: {vram_total} | VRAM free: {vram_free}")


if __name__ == "__main__":
    main()
