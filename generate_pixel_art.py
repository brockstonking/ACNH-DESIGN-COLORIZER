#!/usr/bin/env python3
"""
ACNH Pixel Art Generator & Remapper

Features:
- Remap 32x32 PNGs to ACNH palette and generate QR codes (legacy functionality)
- Optionally generate new 32x32 pixel art variations using a local diffusion model (Hugging Face 'pixel-art-diffusion' or Stable Diffusion via Automatic1111 API)
- Interactive CLI: choose remap or generate, provide prompt, select reference image, number of variations, seed
- Graceful fallback if diffusion libraries not installed
- Output: 32x32 PNGs and 1024x1024 previews in output/generated/

Optional dependencies:
  pip install diffusers torch transformers

"""

import sys
import os
from pathlib import Path
from typing import Optional
from PIL import Image
from PIL import ImageDraw
import shutil
import random
import re


def _load_diffusion_modules():
    """Lazy-load optional diffusion modules.

    This prevents startup crashes from binary/package issues in optional ML stacks.
    """
    try:
        from diffusers import DiffusionPipeline  # type: ignore
        import torch  # type: ignore
        return DiffusionPipeline, torch, None
    except Exception as exc:
        return None, None, exc

SOURCE_DIR = Path("source")
GEN_SOURCE_DIR = Path("generate source")
OUTPUT_DIR = Path("output")
GEN_OUTPUT_DIR = OUTPUT_DIR / "generated"
PREVIEW_LARGE_SIZE = 1024


def maybe_reexec_in_venv() -> None:
    """If run with global Python, re-exec using project's .venv Python."""
    venv_python = Path(".venv") / "Scripts" / "python.exe"
    if not venv_python.exists():
        return
    current = Path(sys.executable).resolve()
    target = venv_python.resolve()
    if current != target:
        print("[info] Re-launching with project .venv Python for dependency consistency...")
        os.execv(str(target), [str(target), *sys.argv])

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def ensure_dirs():
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    GEN_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    GEN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_image(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGBA")
    if img.size != (32, 32):
        raise ValueError(f"Image must be 32x32 pixels, got {img.size}")
    return img

def save_preview(img: Image.Image, out_path: Path):
    img.save(out_path)
    large = img.resize((PREVIEW_LARGE_SIZE, PREVIEW_LARGE_SIZE), Image.NEAREST)
    large.save(out_path.parent / (out_path.stem + "_large.png"))

def ask_yes_no(prompt: str) -> bool:
    return input(prompt + " (y/n): ").strip().lower().startswith("y")

def ask_int(prompt: str, default: int = 1) -> int:
    val = input(f"{prompt} [{default}]: ").strip()
    return int(val) if val.isdigit() else default

def ask_str(prompt: str, default: str = "") -> str:
    val = input(f"{prompt} [{default}]: ").strip()
    return val if val else default


def _extract_colors_from_prompt(prompt: str) -> list[tuple[int, int, int]]:
    mapping = {
        "white": (255, 255, 255),
        "black": (0, 0, 0),
        "red": (220, 40, 40),
        "blue": (40, 90, 220),
        "green": (40, 170, 70),
        "yellow": (240, 220, 50),
        "orange": (230, 140, 50),
        "purple": (160, 90, 210),
        "pink": (240, 130, 180),
        "brown": (145, 95, 55),
        "gray": (140, 140, 140),
        "grey": (140, 140, 140),
        "cyan": (60, 200, 220),
    }
    words = re.findall(r"[a-zA-Z]+", prompt.lower())
    colors = [mapping[w] for w in words if w in mapping]
    if not colors:
        colors = [(40, 90, 220), (255, 255, 255)]
    # Preserve order and uniqueness
    out: list[tuple[int, int, int]] = []
    for c in colors:
        if c not in out:
            out.append(c)
    return out[:6]


def _procedural_pixel_art(prompt: str, ref_path: Optional[Path], seed: Optional[int], index: int) -> Image.Image:
    """Generate a lightweight 32x32 RGBA pixel-art fallback.

    This guarantees generation even when diffusion models are unavailable.
    """
    rng_seed = (seed if seed is not None else random.randint(1, 10_000_000)) + index
    rng = random.Random(rng_seed)

    img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    colors = _extract_colors_from_prompt(prompt)
    primary = colors[0]
    secondary = colors[1] if len(colors) > 1 else (255, 255, 255)
    accent = colors[2] if len(colors) > 2 else primary

    # If a reference exists, sample a couple of colors from it.
    if ref_path and ref_path.exists():
        try:
            ref = Image.open(ref_path).convert("RGBA").resize((32, 32), Image.NEAREST)
            pixels = list(ref.getdata())
            opaque = [p[:3] for p in pixels if p[3] > 0]
            if opaque:
                primary = opaque[rng.randrange(0, len(opaque))]
                secondary = opaque[rng.randrange(0, len(opaque))]
        except Exception:
            pass

    lower = prompt.lower()
    is_border = "border" in lower or ("left" in lower and "right" in lower)

    if is_border:
        # Left and right decorative borders
        for y in range(0, 32, 4):
            draw.rectangle([0, y, 2, min(31, y + 2)], fill=primary + (255,))
            draw.rectangle([29, y, 31, min(31, y + 2)], fill=primary + (255,))
            if y + 1 < 32:
                draw.point((1, y + 1), fill=secondary + (255,))
                draw.point((30, y + 1), fill=secondary + (255,))

    # Add simple motif clusters (rose-like blobs or generic petals)
    motif_count = 4 if is_border else 6
    for _ in range(motif_count):
        cx = rng.randint(3, 28)
        cy = rng.randint(3, 28)
        motif_color = secondary if rng.random() < 0.7 else accent
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]:
            x, y = cx + dx, cy + dy
            if 0 <= x < 32 and 0 <= y < 32:
                draw.point((x, y), fill=motif_color + (255,))
        if 0 <= cy + 2 < 32:
            draw.point((cx, cy + 2), fill=primary + (255,))

    return img

# ---------------------------------------------------------------------------
# Pixel Art Generation (Diffusion)
# ---------------------------------------------------------------------------
def generate_pixel_art(prompt: str, ref_path: Optional[Path], num: int, seed: Optional[int]) -> list[Path]:
    DiffusionPipeline, torch, load_error = _load_diffusion_modules()
    pipe = None
    device = "cpu"

    if DiffusionPipeline is None or torch is None:
        print("Diffusion stack unavailable; using procedural fallback generator.")
        print(f"Details: {load_error}")
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        token = os.getenv("HUGGINGFACE_HUB_TOKEN") or os.getenv("HF_TOKEN")
        env_model = os.getenv("PIXEL_DIFFUSION_MODEL", "").strip()
        model_candidates = [
            m for m in [
                env_model if env_model else None,
                "stabilityai/stable-diffusion-2-1-base",
                "runwayml/stable-diffusion-v1-5",
            ] if m
        ]

        for model_id in model_candidates:
            try:
                print(f"Loading diffusion model: {model_id}")
                pipe = DiffusionPipeline.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                    token=token,
                )
                pipe = pipe.to(device)
                break
            except Exception as exc:
                print(f"Could not load model '{model_id}': {exc}")
                pipe = None

        if pipe is None:
            print("No diffusion model could be loaded; falling back to procedural generator.")

    out_paths = []
    generator = torch.manual_seed(seed) if (seed is not None and torch is not None) else None
    for i in range(1, num+1):
        print(f"Generating variation {i}...")
        if pipe is not None:
            try:
                image = pipe(
                    prompt,
                    num_inference_steps=30,
                    generator=generator,
                    output_type="pil",
                    height=32,
                    width=32,
                ).images[0]
            except Exception:
                # Some SD pipelines require larger dimensions; generate then downsample.
                image = pipe(
                    prompt,
                    num_inference_steps=30,
                    generator=generator,
                    output_type="pil",
                    height=256,
                    width=256,
                ).images[0]
                image = image.resize((32, 32), Image.NEAREST)
        else:
            image = _procedural_pixel_art(prompt, ref_path, seed, i)

        if image.size != (32, 32):
            image = image.resize((32, 32), Image.NEAREST)

        if image.mode != "RGBA":
            image = image.convert("RGBA")

        out_path = GEN_OUTPUT_DIR / f"generated_variation_{i}.png"
        image.save(out_path)
        save_preview(image, out_path)
        out_paths.append(out_path)
    return out_paths

# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main():
    maybe_reexec_in_venv()
    ensure_dirs()

    print("\nACNH Pixel Art Generator & Remapper")
    print("-----------------------------------")
    print("Place your quantized 32x32 PNG in 'source/' OR choose to generate new art from prompt.")
    print("You can also put a reference image in 'generate source/' to guide generation.")
    if not GEN_SOURCE_DIR.exists():
        GEN_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
        print("Created 'generate source' folder for optional reference images.")

    use_generate = ask_yes_no("Would you like to generate new pixel art variations instead of remapping?")
    if use_generate:
        ref_img = None
        ref_files = list(GEN_SOURCE_DIR.glob("*.png"))
        if ref_files:
            print(f"Reference image found: {ref_files[0].name}")
            if ask_yes_no("Use reference image to guide generation?"):
                ref_img = ref_files[0]
        else:
            print("No reference image found in 'generate source'.")
        prompt = ask_str("Enter your text prompt", "cute frog head facing forward, retro pixel art style, limited palette, transparent background")
        num = ask_int("How many variations to generate?", 1)
        seed = ask_int("Seed (optional, blank for random)", None)
        out_paths = generate_pixel_art(prompt, ref_img, num, seed)
        if not out_paths:
            print("No images generated.")
            return
        print("\nGenerated images:")
        for i, p in enumerate(out_paths, 1):
            print(f"  {i}: {p}")
        use_gen = ask_str("Use one of these generated images as the new source for QR code? (number or n)", "n")
        if use_gen.isdigit() and 1 <= int(use_gen) <= len(out_paths):
            chosen = out_paths[int(use_gen)-1]
            print(f"Using {chosen.name} as source for QR code generation.")
            # Copy to source/ for remapping and QR
            shutil.copy2(chosen, SOURCE_DIR / "chosen_generated.png")
            # Continue with remapping and QR code generation (call legacy script or function)
            print("Run script.py to remap and generate QR code from chosen image.")
        else:
            print("No generated image selected for QR code. Exiting.")
        return
    else:
        print("Proceeding with legacy remapping and QR code generation.")
        print("Run script.py as usual.")

if __name__ == "__main__":
    main()
