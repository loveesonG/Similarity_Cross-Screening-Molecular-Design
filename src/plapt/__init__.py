# src/plapt/__init__.py
# 桥接 vendored PLAPT 包，使 `from plapt.plapt import Plapt` 可正常工作。
# src/custom/plapt_vendor/plapt.py 包含真正的 Plapt 实现；
# src/plapt/scorer.py 包含项目封装层（get_target_sequence 等）。
import sys
from pathlib import Path

_VENDORED_DIR = Path(__file__).resolve().parent.parent / "custom" / "plapt_vendor"

# 将 vendored plapt.py 作为 plapt.plapt 子模块注册到 sys.modules
if "plapt.plapt" not in sys.modules and _VENDORED_DIR.exists():
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("plapt.plapt", _VENDORED_DIR / "plapt.py")
    _mod = _ilu.module_from_spec(_spec)
    sys.modules["plapt.plapt"] = _mod
    _spec.loader.exec_module(_mod)
