"""Command‑line interface for the menu analysis pipeline.

This script provides a simple entry point to run the complete pipeline
from a terminal. It accepts a menu image, runs the vision–language
model to extract dishes, refines their dietary tags and explanations
using the `DietaryInterpreter` and prints a tabular summary to
standard output.

Usage
-----
```
python -m menu.cli path/to/menu.jpg --training-data path/to/training_data.csv
```

The `--no-refine` flag will skip the refinement step and print the raw
output from the VLM.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List

from .ollama_vlm import MenuVLM
from .dietary_interpreter import DietaryInterpreter
from .ollama_support import check_ollama, demo_menu_response, is_demo_mode_enabled, unavailable_message


def _print_table(dishes: List[Dict[str, Any]]) -> None:
    """Print a list of dishes in a simple table format.

    The table includes the dish name, each dietary tag, the confidence and
    the explanation. Boolean values are rendered as `True`, `False` or
    `None`.
    """
    headers = [
        "Name",
        "veg",
        "vegan",
        "nonveg",
        "dairy",
        "nuts",
        "eggs",
        "seafood",
        "spicy",
        "gluten_free",
        "confidence",
        "explanation",
    ]
    # Build rows and compute column widths
    rows: List[List[str]] = []
    col_widths = [len(h) for h in headers]
    for dish in dishes:
        tags = dish.get("tags", {})
        row: List[str] = [
            dish.get("name", ""),
            str(tags.get("veg")),
            str(tags.get("vegan")),
            str(tags.get("nonveg")),
            str(tags.get("dairy")),
            str(tags.get("nuts")),
            str(tags.get("eggs")),
            str(tags.get("seafood")),
            str(tags.get("spicy")),
            str(tags.get("gluten_free")),
            f"{dish.get('confidence', 0):.2f}",
            dish.get("explanation", ""),
        ]
        rows.append(row)
        for idx, cell in enumerate(row):
            width = len(cell)
            if width > col_widths[idx]:
                col_widths[idx] = width
    # Print header
    def print_separator() -> None:
        line = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
        print(line)

    print_separator()
    header_cells = []
    for idx, h in enumerate(headers):
        header_cells.append(" " + h.ljust(col_widths[idx]) + " ")
    print("|" + "|".join(header_cells) + "|")
    print_separator()
    # Print each row
    for row in rows:
        cell_strs = []
        for idx, cell in enumerate(row):
            cell_strs.append(" " + cell.ljust(col_widths[idx]) + " ")
        print("|" + "|".join(cell_strs) + "|")
    print_separator()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse a menu image and output dish information.")
    parser.add_argument("image", type=str, help="Path to the menu image file")
    parser.add_argument(
        "--training-data",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "training_data.csv"),
        help="Path to the training data CSV used by the dietary classifier",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Probability threshold for classifier (between 0 and 1)",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Skip the dietary interpreter and print the raw VLM output",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ollama model name to use for vision (example: llava:7b).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()
    # Configure logging
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    # Preflight Ollama availability (so failures are actionable).
    base_url = "http://127.0.0.1:11434"
    status = check_ollama(base_url=base_url)
    if not status.reachable:
        if is_demo_mode_enabled():
            logging.warning("Ollama unavailable; using demo mode output.")
            payload = demo_menu_response(model_label="demo (Ollama unavailable)")
            _print_table(payload.get("dishes", []))
            return
        raise SystemExit(unavailable_message(status.base_url))

    # Instantiate VLM and run inference
    vlm = MenuVLM(model=args.model or "knoopx/mobile-vlm:3b-fp16", base_url=status.base_url)
    logging.info("Running vision–language model on %s", args.image)
    result = vlm.analyze_image(args.image)
    dishes = result.get("dishes", [])
    if not args.no_refine:
        interpreter = DietaryInterpreter(args.training_data, threshold=args.threshold)
        logging.info("Refining tags and explanations using dietary interpreter")
        dishes = interpreter.interpret_menu(dishes)
    else:
        logging.info("Skipping refinement; using raw VLM output")
    _print_table(dishes)


if __name__ == "__main__":
    main()