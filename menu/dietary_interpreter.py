"""Dietary Interpreter module.

This module exposes a :class:`DietaryInterpreter` class which refines
the structured output from a vision–language model (VLM). The class
combines a traditional multi‑label text classifier with a language
model to provide more reliable dietary tags and concise
natural‑language explanations for detected dishes.

The core workflow consists of two stages:

1. **Tag refinement** – A TF‑IDF based multi‑label classifier is
   trained on a small curated dataset mapping dish names to Boolean
   dietary attributes. For each incoming dish the classifier
   estimates the probability of each tag. Tags are set to ``True``
   or ``False`` if the classifier is sufficiently confident; values
   in the indeterminate range remain ``None``. These refined tags
   either override or confirm the VLM’s initial tags depending on
   the classifier’s confidence.

2. **Explanation generation** – A succinct CEFR‑B1 sentence is
   generated or edited using the configured Ollama model. The
   explanation summarises the dish and its dietary properties,
   explicitly noting any uncertain attributes. Calorie information
   is never guessed.

Example
-------

>>> interpreter = DietaryInterpreter("/path/to/training.csv")
>>> dishes = [
...     {"name": "Caesar salad", "tags": {"veg": None, "dairy": True}, "explanation": None, "confidence": 0.92}
... ]
>>> refined = interpreter.interpret_menu(dishes)
>>> refined[0]["tags"]["veg"]
False
>>> print(refined[0]["explanation"])
The Caesar salad contains dairy and is not vegetarian; other attributes are uncertain.

This module requires an Ollama service to be running at the specified
``base_url``. The default model name and service URL can be
overridden via constructor arguments.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import re
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from .ollama_support import check_ollama, is_demo_mode_enabled, unavailable_message

__all__ = ["DietaryInterpreter"]

logger = logging.getLogger(__name__)


@dataclass
class DietaryInterpreter:
    """Refine VLM dish outputs and generate human‑readable explanations.

    Parameters
    ----------
    training_data_path : str | Path
        Location of a CSV file containing training examples. Each row
        must define a ``name`` column for the dish name and Boolean
        columns corresponding to the known dietary labels (see
        :attr:`_labels`). Empty cells represent unknown values. The
        included CSV file in this repository provides a few hundred
        hand‑labelled examples.
    threshold : float, optional
        Probability cut‑off above which a label is considered present
        (``True``) and below ``1 - threshold`` to be absent
        (``False``). Intermediate probabilities yield an indeterminate
        value (``None``). Defaults to ``0.6``.
    model : str, optional
        Name of the Ollama model used to generate natural language
        explanations. Defaults to ``"gemma3:1b"``.
    base_url : str, optional
        Base URL of the running Ollama service. Defaults to
        ``"http://localhost:11434"``.
    timeout : int, optional
        Timeout in seconds for HTTP requests to the Ollama service.
        Defaults to ``120``.

    Notes
    -----
    Upon instantiation the interpreter immediately fits a text
    classifier on the provided training data. Subsequent calls to
    :meth:`interpret_menu` will reuse the trained model and the
    pre‑computed TF‑IDF vectoriser.
    """

    training_data_path: str | Path
    threshold: float = 0.6
    model: str = "gemma3:1b"
    base_url: str = "http://localhost:11434"
    timeout: int = 120
    _CATEGORY_HINTS = [
        ("salad", "Salads"),
        ("soup", "Soups"),
        ("pizza", "Pizzas"),
        ("pasta", "Pasta"),
        ("burger", "Burgers"),
        ("sandwich", "Sandwiches"),
        ("taco", "Tacos"),
        ("rice", "Rice"),
        ("noodle", "Noodles"),
        ("curry", "Curries"),
        ("dessert", "Desserts"),
        ("sweet", "Desserts"),
        ("starter", "Starters"),
        ("appetizer", "Starters"),
        ("fries", "Sides"),
        ("side", "Sides"),
        ("beverage", "Beverages"),
        ("drink", "Beverages"),
    ]
    # Internal attributes initialised post construction
    _vectorizer: TfidfVectorizer = field(init=False, repr=False)
    _classifier: OneVsRestClassifier = field(init=False, repr=False)
    _labels: List[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Validate and normalise the training data path
        path = Path(self.training_data_path)
        if not path.is_file():
            raise FileNotFoundError(f"Training data file not found: {path}")
        self.training_data_path = path

        # Define the list of supported dietary labels. These labels
        # correspond exactly to columns in the training data and the
        # keys in the VLM tag dictionaries.
        self._labels = [
            "veg",
            "vegan",
            "nonveg",
            "dairy",
            "nuts",
            "eggs",
            "seafood",
            "spicy",
            "gluten_free",
        ]

        # Train the classifier on the provided examples
        self._train_classifier()

    def _norm_price(self, v) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        # common cases: ["$12", "12", "12.0", "12.00", "USD 12"]
        m = re.search(r'(\$?\s*\d+(?:[.,]\d{2})?)', s)
        return m.group(1).replace(" ", "") if m else s or None



    def _norm_category(self, dish: Dict[str, Any]) -> Optional[str]:
        # prefer explicit fields if present
        cat = (
            dish.get("category")
            or dish.get("section")
            or dish.get("group")
            or dish.get("heading")
            or dish.get("course")
        )
        if isinstance(cat, str) and cat.strip():
            return cat.strip()
        # light inference from the name as a fallback
        name = (dish.get("name") or "").lower()
        for key, label in self._CATEGORY_HINTS:
            if key in name:
                return label
        return None

    def _load_training_data(self) -> Iterable[tuple[str, List[int]]]:
        """Parse the training CSV and yield dish names with label vectors.

        Unknown or empty label values are treated as negatives during
        training. This conservative approach avoids falsely labelling
        unseen dishes as positive examples while still allowing the
        classifier to learn from the available positive examples.

        Yields
        ------
        tuple[str, List[int]]
            A tuple of the dish name and a list of binary label
            indicators aligned with :attr:`_labels`.
        """
        path = Path(self.training_data_path)
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = " ".join([
                    row.get("name", "").strip(),
                    row.get("category", "").strip(),
                    row.get("keywords", "").strip()
                ]).strip()
                labels_vector: List[int] = []
                for label in self._labels:
                    raw = row.get(label, "").strip().lower()
                    if raw == "true":
                        labels_vector.append(1)
                    elif raw == "false":
                        labels_vector.append(0)
                    else:
                        # Unknown or missing values default to 0
                        labels_vector.append(0)
                yield name, labels_vector

    

    def _train_classifier(self) -> None:
        """Fit a multi‑label classifier on the training data.

        The classifier pipeline comprises a term frequency–inverse
        document frequency (TF‑IDF) vectoriser over uni‑ and bi‑grams
        followed by a one‑vs‑rest logistic regression. Each label is
        treated independently; no assumption is made about mutual
        exclusivity.
        """
        logger.info("Training dietary classifier from %s", self.training_data_path)
        # Extract names and label arrays
        names: List[str] = []
        label_matrix: List[List[int]] = []
        for name, vector in self._load_training_data():
            names.append(name)
            label_matrix.append(vector)
        if not names:
            raise ValueError(f"Training file {self.training_data_path} contained no data")

        # Configure and fit the vectoriser
        vectoriser = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        X = vectoriser.fit_transform(names)

        # Train a one‑vs‑rest logistic regression for multi‑label
        base_clf = LogisticRegression(max_iter=1000, solver="liblinear")
        classifier = OneVsRestClassifier(base_clf)
        classifier.fit(X, np.array(label_matrix))

        self._vectorizer = vectoriser
        self._classifier = classifier
        logger.info("Classifier trained on %d examples", len(names))

    def _predict_proba(self, name: str) -> List[float]:
        """Predict the probability of each tag for a given dish name.

        Parameters
        ----------
        name : str
            Dish name to be classified.

        Returns
        -------
        List[float]
            A list of probabilities corresponding to each label in
            :attr:`_labels`.
        """
        vec = self._vectorizer.transform([name])
        # Use the classifier's predict_proba if available (preferred)
        if hasattr(self._classifier, "predict_proba"):
            proba = self._classifier.predict_proba(vec)[0]
            return [float(p) for p in proba]
        # Otherwise derive probabilities from the decision function
        decision = self._classifier.decision_function(vec)[0]
        from scipy.special import expit
        return [float(expit(score)) for score in decision]
    
    def _enforce_consistency(
        self,
        tags: Dict[str, Optional[bool]],
        probs: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Optional[bool]]:
        """Make mutually-exclusive tags consistent.

        Rules:
        - If vegan is True → veg=True and nonveg/dairy/eggs/seafood=False.
        - If nonveg is True → veg=False and vegan=False.
        - If both veg and nonveg are True, keep the one with higher
          probability (if probs provided) and clear the other.
        """
        tags = dict(tags)  # copy

        def p(label: str) -> float:
            return (probs or {}).get(label, 0.5)

        # Vegan implies vegetarian and no animal products
        if tags.get("vegan") is True:
            tags["veg"] = True
            tags["nonveg"] = False
            for k in ("dairy", "eggs", "seafood"):
                if tags.get(k) is True:
                    tags[k] = False

        # Non-veg contradicts veg/vegan
        if tags.get("nonveg") is True:
            tags["vegan"] = False
            # if explicitly non-veg, veg should normally be False
            if tags.get("veg") is True:
                # break tie via probabilities
                if p("veg") >= p("nonveg"):
                    tags["nonveg"] = False
                else:
                    tags["veg"] = False

        # Catch any remaining veg/nonveg clashes
        if tags.get("veg") is True and tags.get("nonveg") is True:
            if p("veg") >= p("nonveg"):
                tags["nonveg"] = False
            else:
                tags["veg"] = False

        return tags


    def refine_tags(self, name: str, initial_tags: Dict[str, Any]) -> Dict[str, Optional[bool]]:
        """
        Refine tags but NEVER override VLM hard negatives such as:
        - nonveg=True
        - dairy=True
        - eggs=True
        - seafood=True
        The classifier only helps when the VLM is uncertain (None).
        """
        probabilities = self._predict_proba(name)

        refined = {}

        for idx, label in enumerate(self._labels):
            vlm_val = initial_tags.get(label)
            prob = probabilities[idx]

            # If VLM says True → KEEP IT TRUE (classifier cannot override)
            if vlm_val is True:
                refined[label] = True
                continue

            # If VLM says False → KEEP IT FALSE (classifier cannot override)
            if vlm_val is False:
                refined[label] = False
                continue

            # If VLM is None → classifier may fill
            if prob >= self.threshold:
                refined[label] = True
            elif prob <= (1.0 - self.threshold):
                refined[label] = False
            else:
                refined[label] = None

        # Final consistency rules:

        # 1. If nonveg=True → must NOT be veg/vegan
        if refined.get("nonveg") is True:
            refined["veg"] = False
            refined["vegan"] = False

        # 2. If vegan=True → no nonveg/dairy/eggs/seafood
        if refined.get("vegan") is True:
            refined["veg"] = True
            refined["nonveg"] = False
            for x in ("dairy", "eggs", "seafood"):
                refined[x] = False

        # 3. If a dish is tagged as both nonveg and veg (a contradiction),
        #    and it contains dairy but no seafood or eggs, treat it as vegetarian.
        #    This fixes milkshakes and similar drinks without affecting steak + cream.
        if (
            refined.get("nonveg") is True
            and refined.get("veg") is True
            and refined.get("dairy") is True
            and not refined.get("seafood")
            and not refined.get("eggs")
        ):
            refined["nonveg"] = False

        return refined




    def _build_explanation_prompt(self, name: str, tags: Dict[str, Optional[bool]], previous: Optional[str]) -> List[Dict[str, str]]:
        """Construct chat prompts for the Ollama API.

        Produces a system message that defines the assistant’s role
        followed by a user message describing the dish, its labels
        and optionally the existing explanation. The helper returns
        the combined message list ready for JSON submission.

        Parameters
        ----------
        name : str
            The dish name.
        tags : Dict[str, Optional[bool]]
            Refined tag dictionary.
        previous : str or None
            Previous explanation to be edited. If ``None`` a new
            explanation is requested.

        Returns
        -------
        List[Dict[str, str]]
            Chat messages for the Ollama API.
        """
        # Human‑readable tag descriptions
        parts: List[str] = []
        for key, value in tags.items():
            if value is True:
                parts.append(f"{key}: yes")
            elif value is False:
                parts.append(f"{key}: no")
            else:
                parts.append(f"{key}: uncertain")
        tags_desc = ", ".join(parts)

        system_prompt = (
            "You are a dietary interpreter that summarises dishes. "
            "Always write one concise sentence in CEFR‑B1 English describing the dish "
            "and its dietary properties. Do not guess calorie information. "
            "Explicitly acknowledge any uncertainties."
        )
        if previous:
            user_content = (
                f"Dish: {name}. Tags: {tags_desc}. "
                f"Current explanation: {previous}. "
                "Rewrite the explanation to be clearer, keeping it to one sentence."
            )
        else:
            user_content = (
                f"Dish: {name}. Tags: {tags_desc}. "
                "Write a one‑sentence explanation."
            )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def generate_explanation(self, name: str, tags: Dict[str, Optional[bool]], previous_explanation: Optional[str] = None) -> str:
        """Generate or refine a plain‑English explanation for a dish.

        This method delegates to the configured Ollama model running at
        :attr:`base_url`. It builds a chat prompt describing the dish
        and its tags, then issues a synchronous HTTP POST request. The
        returned message content is expected to be a single sentence in
        CEFR‑B1 English summarising the dish and noting any uncertain
        dietary attributes. If ``previous_explanation`` is provided the
        model will refine that sentence; otherwise a new sentence is
        generated from scratch.

        Parameters
        ----------
        name : str
            The dish name.
        tags : Dict[str, Optional[bool]]
            The refined tags for the dish.
        previous_explanation : str, optional
            Existing explanation to be edited.

        Returns
        -------
        str
            A single‑sentence explanation trimmed of surrounding
            whitespace.
        """
        # If Ollama is unavailable, keep the pipeline usable:
        # - in demo mode: generate a deterministic, non-model explanation
        # - otherwise: raise a clear actionable error
        status = check_ollama(base_url=self.base_url)
        if not status.reachable:
            if is_demo_mode_enabled():
                bits: List[str] = []
                if tags.get("vegan") is True:
                    bits.append("vegan")
                elif tags.get("veg") is True:
                    bits.append("vegetarian")
                if tags.get("nonveg") is True:
                    bits.append("not vegetarian")
                if tags.get("dairy") is True:
                    bits.append("contains dairy")
                if tags.get("eggs") is True:
                    bits.append("contains egg")
                if tags.get("seafood") is True:
                    bits.append("contains seafood")
                if tags.get("spicy") is True:
                    bits.append("spicy")
                if not bits:
                    bits.append("dietary tags are uncertain")
                return f"{name}: " + ", ".join(bits) + "."
            raise RuntimeError(unavailable_message(status.base_url))

        messages = self._build_explanation_prompt(name, tags, previous_explanation)
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error("Failed to generate explanation for %s: %s", name, exc)
            raise RuntimeError(f"Failed to generate explanation for {name}: {exc}") from exc
        try:
            data: Dict[str, Any] = response.json()
            content: str = data["message"]["content"]
        except (ValueError, KeyError) as exc:
            logger.error("Unexpected response structure from Ollama: %s", response.text)
            raise RuntimeError("Unexpected response structure from Ollama") from exc
        return content.strip()

    def interpret_menu(self, dishes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Refine a list of dishes with improved tags and explanations.

        This is the main entry point for consumers. For each dish the
        method will

        1. Normalise the initial tags by converting null or missing
           values to ``None``.
        2. Apply the classifier to refine the tags based on the dish
           name and the configured :attr:`threshold`.
        3. Generate a succinct explanation via the language model,
           passing through any existing explanation for editing.

        Parameters
        ----------
        dishes : List[Dict[str, Any]]
            A list of dishes as returned by a VLM. Each entry should
            contain at least a ``name`` key and optionally ``tags``,
            ``explanation`` and ``confidence``.

        Returns
        -------
        List[Dict[str, Any]]
            A list of new dish dictionaries with refined ``tags`` and
            fresh ``explanation`` values. The ``confidence`` from the
            original dish is preserved.
        """
        refined_list: List[Dict[str, Any]] = []
        for dish in dishes:
            name = dish.get("name", "").strip()

            # --- keep original price/category (with normalization) ---
            price = self._norm_price(
                dish.get("price") or dish.get("prices") or dish.get("price_text") or dish.get("cost")
            )
            category = self._norm_category(dish)

            # Normalise tags...
            initial_tags: Dict[str, Optional[bool]] = {}
            for label in self._labels:
                val = dish.get("tags", {}).get(label)
                initial_tags[label] = val if val is not None else None

            refined_tags = self.refine_tags(name, initial_tags)

            # Generate/refine one-liner
            explanation = self.generate_explanation(name, refined_tags, dish.get("explanation"))

            refined_list.append({
                "name": name,
                "tags": refined_tags,
                "explanation": explanation,
                "description": dish.get("description") or explanation,  # UI one-line friendly
                "price": price,               # ✅ now passed through
                "category": category,         # ✅ now passed through
                "confidence": dish.get("confidence"),
            })
        return refined_list