
import os
import base64
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

def encode_image_data_uri(path):
    suffix = Path(path).suffix.lower().lstrip(".")
    mime = {
        "jpg": "image/jpeg", "jpeg": "image/jpeg",
        "png": "image/png", "webp": "image/webp",
        "bmp": "image/bmp",
    }.get(suffix, "image/png")
    raw = Path(path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def grok_compare_images(client, src_path, out_path):
    src_data_uri = encode_image_data_uri(src_path)
    out_data_uri = encode_image_data_uri(out_path)
    messages = [
        {"role": "system", "content": "You are an expert at comparing pixel art images for Animal Crossing designs. Report any major color mismatches, palette errors, or loss of vibrancy."},
        {"role": "user", "content": [
            {"type": "text", "text": "Compare the source image (original design) and the output image (remapped to ACNL palette). List any colors or regions that look noticeably off, and rate the overall palette accuracy."},
            {"type": "image_url", "image_url": {"url": src_data_uri}},
            {"type": "image_url", "image_url": {"url": out_data_uri}},
        ]},
    ]
    model = "grok-2-vision-latest"
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=1024,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        return f"Error: {exc}"


def main():
    load_dotenv()
    api_key = os.getenv("GROK_API_KEY")
    if not api_key:
        print("GROK_API_KEY not found in .env")
        return
    client = OpenAI(api_key=api_key, base_url="https://api.x.ai/v1")
    source_dir = Path("source")
    output_dir = Path("output")
    output_folders = sorted(output_dir.glob("20*"), reverse=True)
    if not output_folders:
        print("No output folders found.")
        return
    latest = output_folders[0]
    print(f"Checking outputs in: {latest}")
    for img_folder in latest.iterdir():
        if not img_folder.is_dir():
            continue
        src_file = source_dir / f"{img_folder.name}.png"
        out_file = img_folder / "preview_remapped.png"
        if not src_file.exists() or not out_file.exists():
            print(f"Missing files for {img_folder.name}")
            continue
        print(f"Comparing {img_folder.name}...")
        result = grok_compare_images(client, src_file, out_file)
        print(f"Result for {img_folder.name}:\n{result}\n")

if __name__ == "__main__":
    main()
