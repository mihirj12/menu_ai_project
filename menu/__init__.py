"""Top‑level package for the menu analysis project.

This package exposes the high‑level classes `MenuVLM` and
`DietaryInterpreter`. They can be imported as follows:

```python
from menu.ollama_vlm import MenuVLM
from menu.dietary_interpreter import DietaryInterpreter
```

Additionally, the command‑line interface can be executed with
`python -m menu.cli`, and the FastAPI application is available as
`menu.app:app`.
"""

try:
    from .ollama_vlm import MenuVLM  # noqa: F401
    from .dietary_interpreter import DietaryInterpreter  # noqa: F401
except ModuleNotFoundError:
    # Allow `import menu` to succeed even if optional runtime deps aren't installed yet.
    # Users will see the actionable dependency installation steps in the README.
    pass