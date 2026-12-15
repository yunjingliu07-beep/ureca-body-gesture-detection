"""Make unused CNN imports lazy in an isolated Envision 3.0.8 environment."""

from importlib.metadata import distribution
from pathlib import Path
import sys


def main():
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Run this with the isolated Envision virtual environment's Python.")
    installed = distribution("envisionhgdetector")
    if installed.version != "3.0.8":
        raise SystemExit("This compatibility edit is specific to envisionhgdetector 3.0.8.")
    package = installed.locate_file("envisionhgdetector").resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("Install Envision in this virtual environment before applying the edit.")
    init = package / "__init__.py"
    detector = package / "detector.py"
    if sys.platform == "darwin":
        native_openmp = Path(__file__).resolve().parents[1] / ".runtime/r/lib/libomp.dylib"
        if native_openmp.is_file():
            library = Path(sys.prefix) / "lib/ureca-openmp/libomp.dylib"
            library.parent.mkdir(exist_ok=True)
            if not library.is_symlink() and not library.exists():
                library.symlink_to(native_openmp)
    if "URECA: lazy model exports" in init.read_text():
        return
    init_source = init.read_text()
    detector_source = detector.read_text()
    cnn_import = "from .model_cnn import GestureModel"
    combined_import = "from .model_combined import CombinedGestureModel, CombinedConfig"
    if not all(text in source for text, source in ((cnn_import, init_source), (cnn_import, detector_source),
                                                 (combined_import + ", load_combined_model", init_source),
                                                 (combined_import, detector_source))):
        raise SystemExit("Installed Envision source does not match the pinned release.")
    init_source = "\n".join(line for line in init_source.splitlines()
                            if not line.startswith((cnn_import, combined_import)))
    init_source += """

# URECA: lazy model exports. The LightGBM path requires no TensorFlow runtime.
def __getattr__(name):
    if name == "GestureModel":
        from .model_cnn import GestureModel
        return GestureModel
    if name in {"CombinedGestureModel", "CombinedConfig", "load_combined_model"}:
        from . import model_combined
        return getattr(model_combined, name)
    raise AttributeError(name)
"""
    detector_source = "\n".join(line for line in detector_source.splitlines()
                                if not line.startswith((cnn_import, combined_import))) + "\n"
    detector_source = detector_source.replace(
        "            combined_config = CombinedConfig(",
        f"            {combined_import}\n            combined_config = CombinedConfig(")
    detector_source = detector_source.replace(
        "            self.model = GestureModel(self.config)",
        f"            {cnn_import}\n            self.model = GestureModel(self.config)")
    detector.write_text(detector_source)
    init.write_text(init_source)
    print(f"Deferred Envision's optional CNN imports in {package}")


if __name__ == "__main__":
    main()
