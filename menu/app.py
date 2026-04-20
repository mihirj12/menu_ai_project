"""Minimal FastAPI web interface for the menu analysis pipeline.

This module defines a FastAPI application that exposes the menu
analysis pipeline over HTTP. Users can upload an image of a menu and
receive structured information about the dishes in JSON format. An
optional refinement step uses the dietary interpreter to clean up the
tags and explanations.

To run the server locally:

```
uvicorn menu.app:app --reload
```

Then navigate to http://localhost:8000 in your browser to use the
built‑in HTML upload form.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .ollama_vlm import MenuVLM
from .dietary_interpreter import DietaryInterpreter
from .ollama_support import (
    check_ollama,
    demo_menu_response,
    is_demo_mode_enabled,
    unavailable_message,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Menu Analysis API", description="Upload a menu image and receive structured dish information.")

# Mount a static directory for serving the front‑end assets. The directory
# `static` lives in the parent folder of this module (menu_ai_project/static).
_static_dir = Path(__file__).resolve().parents[1] / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


class DishModel(BaseModel):
    name: str
    # On Python versions earlier than 3.10 the union syntax `bool | None`
    # isn’t valid. Use Optional[bool] instead to express a value that
    # may be either a boolean or None.
    price: Optional[str] = None    
    category: Optional[str] = None
    tags: Dict[str, Optional[bool]]
    explanation: Optional[str] = None
    confidence: Optional[float] = None


class MenuResponse(BaseModel):
    model: Optional[str] = None        
    runtime_ms: Optional[int] = None  
    dishes: List[DishModel]


def _get_training_path() -> Path:
    """Return the absolute path to the training data CSV.

    The file is expected to live in the parent directory of this module.
    """
    current_dir = Path(__file__).resolve().parents[1]
    return current_dir / "training_data.csv"


@app.post("/analyze", response_model=MenuResponse)
async def analyze(
    image: UploadFile = File(...),
    refine: bool = Form(True),
    threshold: float = Form(0.6),
    model: Optional[str] = Form(None),
) -> Dict[str, object]:
    """Analyse an uploaded menu image and return dish information.

    Parameters
    ----------
    image : UploadFile
        Menu image uploaded by the client.
    refine : bool, form field, optional (default=True)
        Whether to run the dietary interpreter to refine tags and
        explanations.
    threshold : float, form field, optional (default=0.6)
        Threshold for the classifier when refining tags.
    """
    start = time.perf_counter()

    # pick model (fallback to a vision-capable default)
    chosen = model or "knoopx/mobile-vlm:3b-fp16"
    # Save upload to temporary file because Ollama API expects a file path
    # Pick a safe filename and suffix
    safe_name = os.path.basename(image.filename) if image.filename else "upload"
    # prefer extension from filename; else guess from content_type; else fall back to .jpg
    suffix = Path(safe_name).suffix or (mimetypes.guess_extension(getattr(image, "content_type", "") or "") or ".jpg")

    # Save upload to a temporary file (Ollama wants a real file path)
    content = await image.read()  # stays in memory once; fine for typical menu photos
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    # Quick preflight: if Ollama isn't reachable and demo mode isn't enabled,
    # fail fast with an actionable message. This avoids confusing stack traces.
    base_url = "http://127.0.0.1:11434"
    status = check_ollama(base_url=base_url)
    if not status.reachable:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass
        if is_demo_mode_enabled():
            return demo_menu_response(model_label="demo (Ollama unavailable)")
        raise HTTPException(status_code=503, detail=unavailable_message(status.base_url))

    vlm = MenuVLM(model=chosen, base_url=status.base_url)
    logger.info("Received image %s (%d bytes)", image.filename, len(content))
    result = vlm.analyze_image(tmp_path)
    dishes = result.get("dishes", [])
    # Optionally refine
    if refine:
        training_data_path = _get_training_path()
        interpreter = DietaryInterpreter(training_data_path, threshold=threshold)
        dishes = interpreter.interpret_menu(dishes)
    runtime_ms = int((time.perf_counter() - start) * 1000)

    # --------------------------------------------------------
    # CSV LOGGING — each analyze run appends predictions
    # --------------------------------------------------------
    import csv

    csv_path = Path(__file__).resolve().parents[1] / "prediction_log.csv"
    filename = image.filename or "uploaded_image"
    # Extract page_id from filename (menu1.jpg → menu1)
    page_id = Path(filename).stem.lower().rsplit("_", 1)[0]
    # Quality auto-detection (optional)
    fname_lower = filename.lower()
    if "hq" in fname_lower:
        quality = "HQ"
    elif "sd" in fname_lower:
        quality = "SD"
    else:
        quality = None  # you can fill manually later if needed

    # CSV header (written once)
    fieldnames = [
        "page_id", "quality", "model", "latency_seconds",
        "dish_index", "dish_name", "confidence",
        "veg", "vegan", "nonveg", "dairy", "nuts", "eggs", "seafood", "spicy", "gluten_free",
        "explanation"
    ]

    if os.getenv("MENU_AI_LOG_PREDICTIONS", "").strip().lower() in {"1", "true", "yes", "on"}:
        # Create new CSV if not exists
        write_header = not csv_path.exists()

        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()

            for i, d in enumerate(dishes):
                tags = d.get("tags", {})

                writer.writerow({
                    "page_id": page_id,
                    "quality": quality,
                    "model": chosen,
                    "latency_seconds": round(runtime_ms / 1000, 4),
                    "dish_index": i,
                    "dish_name": d.get("name", ""),
                    "confidence": d.get("confidence"),
                    "veg": tags.get("veg"),
                    "vegan": tags.get("vegan"),
                    "nonveg": tags.get("nonveg"),
                    "dairy": tags.get("dairy"),
                    "nuts": tags.get("nuts"),
                    "eggs": tags.get("eggs"),
                    "seafood": tags.get("seafood"),
                    "spicy": tags.get("spicy"),
                    "gluten_free": tags.get("gluten_free"),
                    "explanation": d.get("explanation", ""),
                })

    # Remove the temporary file
    try:
        Path(tmp_path).unlink(missing_ok=True)
    except Exception:
        pass
    return {"model": chosen, "runtime_ms": runtime_ms, "dishes": dishes}


@app.get("/health")
async def health() -> Dict[str, object]:
    base_url = "http://127.0.0.1:11434"
    status = check_ollama(base_url=base_url)
    return {
        "ok": True,
        "demo_mode": is_demo_mode_enabled(),
        "ollama": {"reachable": status.reachable, "base_url": status.base_url, "detail": status.detail},
    }


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    """Serve the HTML front end.

    If an `index.html` file exists in the static directory, return its
    contents. Otherwise fall back to a minimal inline form.
    """
    index_path = _static_dir / "index.html"
    if index_path.is_file():
        return index_path.read_text(encoding="utf-8")
    # Fallback minimal form if static file is missing
    html_content = """
    <html>
    <head><title>Menu Analysis</title></head>
    <body>
        <h1>Upload a Menu Image</h1>
        <form action="/analyze" method="post" enctype="multipart/form-data">
            <input type="file" name="image" accept="image/*" required><br><br>
            <label><input type="checkbox" name="refine" value="true" checked> Refine with dietary interpreter</label><br><br>
            <label>Classifier threshold (0-1): <input type="number" name="threshold" value="0.6" min="0" max="1" step="0.05"></label><br><br>
            <button type="submit">Analyze</button>
        </form>
        <p>Results will be returned as JSON.</p>
    </body>
    </html>
    """
    return html_content

