"""Quick syntax and import check for all modified modules."""
import sys, traceback

files = [
    ("src/brain_regions.py", "src.brain_regions"),
    ("src/models.py",        "src.models"),
    ("src/data_utils.py",    "src.data_utils"),
    ("src/explain.py",       "src.explain"),
    ("src/report_generator.py", "src.report_generator"),
    ("training/train.py",    None),
]

results = []
for fpath, module in files:
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            src = f.read()
        compile(src, fpath, "exec")
        results.append(f"OK  {fpath}")
    except SyntaxError as e:
        results.append(f"ERR {fpath}: {e}")

# Try to import each module
import importlib, os, sys
sys.path.insert(0, ".")
for fpath, module in files:
    if module is None:
        continue
    try:
        if module in sys.modules:
            del sys.modules[module]
        importlib.import_module(module)
        results.append(f"IMPORT OK  {module}")
    except Exception as e:
        results.append(f"IMPORT ERR {module}: {e}")

with open("syntax_check.txt", "w") as f:
    f.write("\n".join(results))
print("Done — see syntax_check.txt")
