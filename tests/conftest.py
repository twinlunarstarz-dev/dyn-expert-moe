"""Pytest bootstrap: expose the staged plugin dir (hyphenated on disk) as the
package ``dyn_expert_moe`` exactly the way the Hermes plugin loader does
(import by path, siblings resolvable), so production modules import unchanged.
"""

import importlib.machinery
import importlib.util
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugin" / "dyn-expert-moe"


def _load_plugin_package():
    if "dyn_expert_moe" in sys.modules:
        return sys.modules["dyn_expert_moe"]
    init_path = PLUGIN_DIR / "__init__.py"
    loader = importlib.machinery.SourceFileLoader("dyn_expert_moe", str(init_path))
    spec = importlib.util.spec_from_loader("dyn_expert_moe", loader, is_package=True)
    spec.submodule_search_locations = [str(PLUGIN_DIR)]
    module = importlib.util.module_from_spec(spec)
    sys.modules["dyn_expert_moe"] = module
    loader.exec_module(module)
    return module


pkg = _load_plugin_package()

budget = pkg.__dict__.get("budget")
if budget is None:
    from dyn_expert_moe import budget  # noqa: F401
