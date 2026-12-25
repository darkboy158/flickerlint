"""Lets ComfyUI load this folder from custom_nodes. The package itself is in src/flickerlint."""

if __name__ != "flickerlint":  # ComfyUI uses the folder's full path as the name
    from .src.flickerlint.comfy_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
else:
    # Python was started one folder up and took this folder for the package. Load the real one in its place.
    import importlib.util
    import sys
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "flickerlint", Path(__file__).parent / "src" / "flickerlint" / "__init__.py")
    sys.modules["flickerlint"] = _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
