"""
Functional test of brain_regions.py using actual CHB01 channel names.
"""
import io, sys
sys.path.insert(0, ".")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from src.brain_regions import (
    resolve_channel_region,
    get_electrode_xy,
    aggregate_by_region,
    build_channel_region_table,
    summarise_regions,
    plot_brain_region_map,
)

CHB01_CHANNELS = [
    "FP1-F7","F7-T7","T7-P7","P7-O1",
    "FP1-F3","F3-C3","C3-P3","P3-O1",
    "FP2-F4","F4-C4","C4-P4","P4-O2",
    "FP2-F8","F8-T8","T8-P8","P8-O2",
    "FZ-CZ","CZ-PZ",
    "P7-T7","T7-FT9","FT9-FT10","FT10-T8","T8-P8",
]

rng = np.random.default_rng(42)
importances = rng.random(len(CHB01_CHANNELS)).astype(np.float32)
importances /= importances.max()

lines = ["=== Channel -> Region mapping ==="]
for ch, imp in zip(CHB01_CHANNELS, importances):
    region = resolve_channel_region(ch)
    xy = get_electrode_xy(ch)
    lines.append(f"  {ch:<18} -> {region:<28}  imp={imp:.3f}")

lines.append("\n=== Region aggregation ===")
agg = aggregate_by_region(CHB01_CHANNELS, importances)
for region, score in list(agg.items())[:8]:
    lines.append(f"  {region:<28}: {score:.4f}")

lines.append("\n=== Top-10 channel table ===")
table = build_channel_region_table(CHB01_CHANNELS, importances, top_n=10)
for row in table:
    lines.append(f"  #{row['rank']:>2}  {row['channel']:<18}  {row['region']:<28}  imp={row['importance']:.4f}")

lines.append("\n=== summary top_regions ===")
summary = summarise_regions(CHB01_CHANNELS, importances)
lines.append("  Top: " + str(summary["top_regions"]))

# Generate the figure
fig = plot_brain_region_map(CHB01_CHANNELS, importances, "Ictal", top_n_highlight=6)
fig.savefig("test_brain_map.png", dpi=120, bbox_inches="tight", facecolor="#0f172a")
lines.append("\nHead map -> test_brain_map.png  OK")

# Bonn single-channel
lines.append("Bonn EEG_Channel_1 -> " + resolve_channel_region("EEG_Channel_1"))

with open("brain_region_test.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("PASS - see brain_region_test.txt and test_brain_map.png")
