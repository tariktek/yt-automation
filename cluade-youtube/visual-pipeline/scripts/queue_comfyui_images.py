import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_SCENES = Path("visual-pipeline/scenes/nvidia-scenes.json")
DEFAULT_WORKFLOW = Path("visual-pipeline/config/comfyui-sd15-text2img-workflow.json")
DEFAULT_OUT = Path("visual-pipeline/outputs/comfyui-jobs")
DEFAULT_NEGATIVE = (
    "cartoon, anime, cyberpunk overload, glossy corporate stock photo, fake smiling portrait, "
    "plastic skin, bad hands, extra fingers, unreadable text, fake logos, distorted chip labels, "
    "watermark, overexposed, blurry subject, low resolution"
)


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


def nodes_by_class(workflow: dict, class_type: str) -> list[dict]:
    return [node for node in workflow.values() if node.get("class_type") == class_type]


def prepare_workflow(
    template: dict,
    scene: dict,
    negative_prompt: str,
    ckpt_name: str | None,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    prefix_root: str,
) -> dict:
    workflow = json.loads(json.dumps(template))

    checkpoint_nodes = nodes_by_class(workflow, "CheckpointLoaderSimple")
    if checkpoint_nodes and ckpt_name:
        checkpoint_nodes[0]["inputs"]["ckpt_name"] = ckpt_name

    latent_nodes = nodes_by_class(workflow, "EmptyLatentImage")
    if latent_nodes:
        latent_nodes[0]["inputs"]["width"] = width
        latent_nodes[0]["inputs"]["height"] = height

    clip_nodes = nodes_by_class(workflow, "CLIPTextEncode")
    if len(clip_nodes) < 2:
        raise SystemExit("Workflow needs two CLIPTextEncode nodes: positive and negative.")
    clip_nodes[0]["inputs"]["text"] = scene["image_prompt"]
    clip_nodes[1]["inputs"]["text"] = negative_prompt

    sampler_nodes = nodes_by_class(workflow, "KSampler")
    if sampler_nodes:
        sampler_nodes[0]["inputs"]["seed"] = seed
        sampler_nodes[0]["inputs"]["steps"] = steps
        sampler_nodes[0]["inputs"]["cfg"] = cfg

    save_nodes = nodes_by_class(workflow, "SaveImage")
    if save_nodes:
        save_nodes[0]["inputs"]["filename_prefix"] = f"{prefix_root}/{scene['scene_id']}"

    return workflow


def post_prompt(server: str, workflow: dict) -> dict:
    body = json.dumps({"prompt": workflow}).encode("utf-8")
    request = urllib.request.Request(
        f"{server.rstrip('/')}/prompt",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise SystemExit(f"Could not reach ComfyUI at {server}. Is it running? {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Queue image prompts to a local ComfyUI server.")
    parser.add_argument("--scenes", type=Path, default=DEFAULT_SCENES)
    parser.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--scene", type=int, action="append", default=[])
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--ckpt", help="ComfyUI checkpoint filename, for example cinematic_sdxl.safetensors")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=432)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cfg", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=0, help="0 means random seed per scene.")
    parser.add_argument("--prefix-root", default="nvidia")
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scenes = selected_scenes(load_scenes(args.scenes), args.scene, args.start, args.end)
    if not scenes:
        raise SystemExit("No scenes selected.")

    template = json.loads(args.workflow.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)

    for scene in scenes:
        seed = args.seed if args.seed else random.randint(1, 2_147_483_647)
        workflow = prepare_workflow(
            template=template,
            scene=scene,
            negative_prompt=DEFAULT_NEGATIVE,
            ckpt_name=args.ckpt,
            width=args.width,
            height=args.height,
            steps=args.steps,
            cfg=args.cfg,
            seed=seed,
            prefix_root=args.prefix_root,
        )

        job_path = args.out / f"{scene['scene_id']}.workflow.json"
        job_path.write_text(json.dumps(workflow, indent=2, ensure_ascii=False), encoding="utf-8")

        if args.dry_run:
            print(f"[dry-run] {scene['scene_id']} -> {job_path}")
            continue

        response = post_prompt(args.server, workflow)
        response_path = args.out / f"{scene['scene_id']}.response.json"
        response_path.write_text(json.dumps(response, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Queued {scene['scene_id']} seed={seed} prompt_id={response.get('prompt_id')}")
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
