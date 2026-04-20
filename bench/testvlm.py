# bench/test_vlm_accuracy.py
import os, io, json, time, argparse, base64, re, csv
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from PIL import Image
import numpy as np
import requests

# Pillow resampling compatibility (Pillow >=10)
if hasattr(Image, "Resampling"):
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
else:
    print("Warning: Pillow<10 detected, consider upgrading for better resampling support")

# --------------------------
# Model presets / aliases
# --------------------------
# You can override these with environment variables:
#   OLLAMA_MOBILE_VLM, OLLAMA_GRANITE
PRESET_MOBILE_VLM = os.getenv("OLLAMA_MOBILE_VLM", "knoopx/mobile-vlm:3b-fp16")
PRESET_GRANITE    = os.getenv("OLLAMA_GRANITE",    "granite-vision:2.0")

MODEL_PRESETS: Dict[str, str] = {
    # friendly aliases
    "mobile": PRESET_MOBILE_VLM,
    "mobile-vlm": PRESET_MOBILE_VLM,
    "granite": PRESET_GRANITE,
    "granite-vision": PRESET_GRANITE,
    # direct passthroughs (if you supply a full tag, it’ll be used as-is)
}

def resolve_model(tag: str) -> str:
    """Map friendly alias to a concrete Ollama model tag; pass through unknowns."""
    t = tag.strip().lower()
    return MODEL_PRESETS.get(t, tag)

# --------------------------
# Schema + prompts
# --------------------------
SYSTEM_PROMPT = """You are a precise OCR+layout assistant specialized in restaurant menus.
Return STRICT JSON only. Do not include any prose.
For the provided image TILE (a cropped region of the full menu), extract dish-level data.

Return an object:
{
  "tile_origin": [tx, ty],  // we will provide this; echo it back unchanged
  "tile_size": [tw, th],
  "dishes": [
    {
      "name": string|null,
      "price": string|null,
      "description": string|null,
      "icons": string[],  // choose from: ["vegan","vegetarian","egg","nut","gluten-free","spicy","halal","jain","contains-dairy","contains-peanuts"]
      "text_span": string, // exact text snippet as seen
      "bbox": [x,y,w,h],   // integers, TILE pixel coords for the dish block
      "icon_boxes": [{"label": string|null, "bbox": [x,y,w,h]}]
    }
  ],
  "ocr_fulltext": string,
  "notes": string  // very brief
}

Rules:
- Coordinates are TILE-relative, origin at top-left of the TILE.
- If unsure, estimate reasonable boxes and keep nulls for unreadable fields.
- Keep JSON valid. No markdown. No trailing commas."""

USER_PROMPT = "Extract dishes, icons, and text from this cropped TILE of a menu image. Return strict JSON per schema. Use integers for bbox. If text is blurry, do your best."

# --------------------------
# Types
# --------------------------
@dataclass
class IconBox:
    label: Optional[str]
    bbox: Tuple[int,int,int,int]

@dataclass
class Dish:
    name: Optional[str]
    price: Optional[str]
    description: Optional[str]
    icons: List[str]
    text_span: str
    bbox: Tuple[int,int,int,int]   # global coords
    icon_boxes: List[IconBox]

# --------------------------
# Helpers
# --------------------------
def b64_image_bytes(img: Image.Image) -> str:
    with io.BytesIO() as buf:
        img.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

def parse_grid(s: str) -> Tuple[int,int]:
    s = s.lower().replace(" ", "")
    if "x" not in s:
        raise ValueError("--grid must be like '2x3'")
    a, b = s.split("x", 1)
    gx, gy = int(a), int(b)
    if gx <= 0 or gy <= 0:
        raise ValueError("grid dims must be positive")
    return gx, gy

def tile_image(img: Image.Image, grid: Tuple[int,int], overlap: float) -> List[Dict[str,Any]]:
    W, H = img.size
    gx, gy = grid
    tiles = []
    step_x = W / gx
    step_y = H / gy
    ovx = int(step_x * overlap / 2.0)
    ovy = int(step_y * overlap / 2.0)
    for iy in range(gy):
        for ix in range(gx):
            x0 = int(max(0, ix*step_x - ovx))
            y0 = int(max(0, iy*step_y - ovy))
            x1 = int(min(W, (ix+1)*step_x + ovx))
            y1 = int(min(H, (iy+1)*step_y + ovy))
            tiles.append({
                "origin": (x0,y0),
                "size": (x1-x0, y1-y0),
                "image": img.crop((x0,y0,x1,y1))
            })
    return tiles

def call_ollama(model: str, b64img: str, tile_origin: Tuple[int,int], tile_size: Tuple[int,int], temperature=0.0) -> Dict[str,Any]:
    """
    Try /api/chat first (newer Ollama). If 404/405/501/etc, fallback to /api/generate (older Ollama).
    Returns: {"latency": float, "text": str, "raw": dict}
    """
    resolved = resolve_model(model)

    # bake tile metadata into system prompt
    sys = SYSTEM_PROMPT
    sys = sys.replace('"tile_origin": [tx, ty]', f'"tile_origin": [{tile_origin[0]}, {tile_origin[1]}]')
    sys = sys.replace('"tile_size": [tw, th]', f'"tile_size": [{tile_size[0]}, {tile_size[1]}]')

    # 1) Try /api/chat
    chat_payload = {
        "model": resolved,
        "options": {"temperature": temperature},
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": USER_PROMPT, "images": [b64img]}
        ],
        "stream": False
    }

    t0 = time.perf_counter()
    try:
        r = requests.post("http://127.0.0.1:11434/api/chat", json=chat_payload, timeout=600)
        if r.status_code == 404 or r.status_code == 405 or r.status_code == 501:
            raise requests.HTTPError(f"{r.status_code} for /api/chat", response=r)
        r.raise_for_status()
        dt = time.perf_counter() - t0
        data = r.json()
        text = (data.get("message", {}) or {}).get("content", "").strip()
        return {"latency": dt, "text": text, "raw": data}
    except requests.HTTPError as e:
        # 2) Fallback to /api/generate (older Ollama multimodal)
        # Combine system + user prompts into a single prompt string
        prompt = (
            "SYSTEM:\n" + sys.strip() + "\n\n" +
            "USER:\n" + USER_PROMPT.strip()
        )
        gen_payload = {
            "model": resolved,
            "prompt": prompt,
            "images": [b64img],
            "options": {"temperature": temperature},
            "stream": False
        }
        t1 = time.perf_counter()
        r2 = requests.post("http://127.0.0.1:11434/api/generate", json=gen_payload, timeout=600)
        r2.raise_for_status()
        dt2 = time.perf_counter() - t1
        data2 = r2.json()
        # /api/generate returns {"response": "..."} when stream=False
        text2 = (data2.get("response") or "").strip()
        return {"latency": dt2, "text": text2, "raw": data2}

def parse_json(s: str) -> Optional[Dict[str,Any]]:
    try:
        return json.loads(s)
    except Exception:
        try:
            i, j = s.find("{"), s.rfind("}")
            if i != -1 and j != -1 and j > i:
                return json.loads(s[i:j+1])
        except Exception:
            return None
    return None



def to_dishes(parsed: Dict[str,Any], tile_origin: Tuple[int,int]) -> List[Dish]:
    ox, oy = tile_origin
    out: List[Dish] = []
    for d in (parsed.get("dishes") or []):
        bbox = d.get("bbox") or [0,0,0,0]
        try:
            x,y,w,h = [int(v) for v in bbox]
        except Exception:
            x,y,w,h = 0,0,0,0
        gx, gy = x+ox, y+oy
        icons = [str(x).lower() for x in (d.get("icons") or [])]
        icon_boxes = []
        for ib in (d.get("icon_boxes") or []):
            bb = ib.get("bbox") or [0,0,0,0]
            try:
                ix,iy,iw,ih = [int(v) for v in bb]
            except Exception:
                ix,iy,iw,ih = 0,0,0,0
            icon_boxes.append(IconBox(label=ib.get("label"), bbox=(ix+ox, iy+oy, iw, ih)))
        out.append(Dish(
            name=d.get("name"),
            price=d.get("price"),
            description=d.get("description"),
            icons=icons,
            text_span=d.get("text_span") or "",
            bbox=(gx, gy, w, h),
            icon_boxes=icon_boxes
        ))
    return out

def iou(a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
    ax,ay,aw,ah = a; bx,by,bw,bh = b
    ax2, ay2 = ax+aw, ay+ah
    bx2, by2 = bx+bw, by+bh
    inter_w = max(0, min(ax2,bx2) - max(ax,bx))
    inter_h = max(0, min(ay2,by2) - max(ay,bx))
    inter = inter_w * inter_h
    uni = aw*ah + bw*bh - inter
    return inter/uni if uni>0 else 0.0

def merge_dishes(dishes: List[Dish], iou_thresh=0.35) -> List[Dish]:
    merged: List[Dish] = []
    used = [False]*len(dishes)
    for i, d in enumerate(dishes):
        if used[i]: continue
        group = [i]
        for j in range(i+1, len(dishes)):
            if used[j]: continue
            if iou(d.bbox, dishes[j].bbox) > iou_thresh:
                group.append(j)
                used[j] = True
        bx0 = min(dishes[k].bbox[0] for k in group)
        by0 = min(dishes[k].bbox[1] for k in group)
        bx1 = max(dishes[k].bbox[0] + dishes[k].bbox[2] for k in group)
        by1 = max(dishes[k].bbox[1] + dishes[k].bbox[3] for k in group)
        names = [dishes[k].name or "" for k in group if dishes[k].name]
        descs = [dishes[k].description or "" for k in group if dishes[k].description]
        texts = [dishes[k].text_span or "" for k in group if dishes[k].text_span]
        prices = [dishes[k].price for k in group if dishes[k].price]
        icons = sorted(set(sum([dishes[k].icons for k in group], [])))
        icon_boxes = []
        for k in group:
            icon_boxes += dishes[k].icon_boxes
        merged.append(Dish(
            name=max(names, key=len) if names else None,
            price=prices[0] if prices else None,
            description=max(descs, key=len) if descs else None,
            icons=icons,
            text_span=max(texts, key=len) if texts else "",
            bbox=(bx0, by0, bx1-bx0, by1-by0),
            icon_boxes=icon_boxes
        ))
    return merged

def coverage_mask(image_size: Tuple[int,int], boxes: List[Tuple[int,int,int,int]]) -> float:
    W, H = image_size
    if W*H == 0: return 0.0
    mask = np.zeros((H, W), dtype=np.uint8)
    for (x,y,w,h) in boxes:
        x0 = max(0, x); y0 = max(0, y)
        x1 = max(0, min(W, x + max(0, w)))
        y1 = max(0, min(H, y + max(0, h)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 1
    return float(mask.sum()) / float(W*H)

def save_model_outputs(out_dir: str, base: str, model: str, dishes: List[Dish], full_img: Image.Image,
                       ocr_texts: List[str], latency_total: float) -> Dict[str,Any]:
    os.makedirs(out_dir, exist_ok=True)
    model_slug = re.sub(r'[^a-z0-9\-.]+','-',resolve_model(model).lower())
    jpath = os.path.join(out_dir, f"{base}_{model_slug}.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump({
            "dishes":[{
                "name":d.name,"price":d.price,"description":d.description,
                "icons":d.icons,"text_span":d.text_span,"bbox":list(d.bbox),
                "icon_boxes":[{"label":ib.label,"bbox":list(ib.bbox)} for ib in d.icon_boxes]
            } for d in dishes],
            "ocr_fulltext":" ".join(ocr_texts),
            "timings":{"latency_total_sec": round(latency_total,3)},
            "notes":"VLM-only, tiled aggregation"
        }, f, ensure_ascii=False, indent=2)
    for i, d in enumerate(dishes, start=1):
        x,y,w,h = d.bbox
        crop = full_img.crop((max(0,x), max(0,y), max(0,x+w), max(0,y+h)))
        crop.save(os.path.join(out_dir, f"{base}_{model_slug}_dish_{i}.jpg"), quality=92)
    W,H = full_img.size
    cov = coverage_mask((W,H), [d.bbox for d in dishes])
    text_chars = len(" ".join(ocr_texts)) + sum(len(d.text_span or "") for d in dishes)
    icon_count = sum(len(d.icon_boxes) for d in dishes)
    return {
        "model": resolve_model(model),
        "latency_sec": round(latency_total,3),
        "dishes": len(dishes),
        "icons": icon_count,
        "text_chars": text_chars,
        "bbox_coverage": round(cov,4),
        "json_path": jpath
    }

# --------------------------
# Runner
# --------------------------
def run(image_path: str, out_dir: str, models: List[str], grid: str, overlap: float, scale: float) -> List[Dict[str,Any]]:
    img = Image.open(image_path).convert("RGB")
    if scale != 1.0:
        W,H = img.size
        img = img.resize((int(W*scale), int(H*scale)), RESAMPLE_LANCZOS)

    gx, gy = parse_grid(grid)
    tiles = tile_image(img, (gx,gy), overlap)
    base = os.path.splitext(os.path.basename(image_path))[0]

    all_results: List[Dict[str,Any]] = []
    for model in models:
        print(f"\n=== {resolve_model(model)} ===")
        per_model_dishes: List[Dish] = []
        per_model_texts: List[str] = []
        latency_total = 0.0
        tiles_valid_json = 0

        for idx, t in enumerate(tiles, start=1):
            b64 = b64_image_bytes(t["image"])
            try:
                resp = call_ollama(model, b64, t["origin"], t["size"])
                latency_total += resp["latency"]
                parsed = parse_json(resp["text"])
                if parsed is not None:
                    tiles_valid_json += 1
                    per_model_texts.append(parsed.get("ocr_fulltext",""))
                    per_model_dishes.extend(to_dishes(parsed, t["origin"]))
                else:
                    per_model_texts.append("")
            except Exception as e:
                print(f"[{resolve_model(model)}] tile {idx}/{len(tiles)} error: {e}")
                per_model_texts.append("")

        merged = merge_dishes(per_model_dishes)
        metrics = save_model_outputs(out_dir, base, model, merged, img, per_model_texts, latency_total)
        metrics["tiles"] = len(tiles)
        metrics["tiles_json_ok"] = tiles_valid_json
        metrics["json_ok_rate"] = round(tiles_valid_json / float(len(tiles)) if tiles else 0.0, 3)
        print(metrics)
        all_results.append(metrics)

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"summary_{base}.csv")
    fieldnames = ["model","latency_sec","tiles","tiles_json_ok","json_ok_rate",
                  "dishes","icons","text_chars","bbox_coverage","json_path"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_results:
            w.writerow(r)
    print(f"\nSummary written to {csv_path}")
    return all_results

# --------------------------
# CLI
# --------------------------
def main():
    ap = argparse.ArgumentParser(description="Benchmark Ollama VLMs on a low-quality menu image using tiling (no CV).")
    ap.add_argument("--image", required=True, help="Path to menu image (e.g., menu1.jpg)")
    ap.add_argument("--out", required=True, help="Output folder for results")
    ap.add_argument(
        "--models",
        nargs="+",
        required=False,
        default=[ "mobile-vlm", "granite" ],
        help=("Ollama model tags or aliases. "
              "Aliases: mobile-vlm -> {}, granite -> {}"
              .format(PRESET_MOBILE_VLM, PRESET_GRANITE))
    )
    ap.add_argument("--grid", type=str, default="2x3", help="Tiling grid, e.g., 2x3")
    ap.add_argument("--overlap", type=float, default=0.2, help="Tile overlap fraction [0..0.5]")
    ap.add_argument("--scale", type=float, default=1.2, help="Resize factor before tiling")
    args = ap.parse_args()
    run(args.image, args.out, args.models, args.grid, args.overlap, args.scale)

if __name__ == "__main__":
    main()
