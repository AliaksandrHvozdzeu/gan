"""
Collect source code from one or more project directories into a single
training corpus (data/input.txt).

Skips binaries, compiled output (target/, build/), minified files,
and lock files. Deduplicates nothing — identical files from multiple
repos are included (they reinforce common patterns for the model).

Usage:
    python prepare.py --sources data/my-project
    python prepare.py --sources data/repo1 data/repo2 data/repo3
"""

import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--sources",   nargs="+", required=True)
parser.add_argument("--output",    default="data/input.txt")
parser.add_argument("--min-chars", type=int, default=10)
args = parser.parse_args()

INCLUDE_EXT = {
    ".java", ".kt", ".scala",
    ".py",
    ".js", ".ts",
    ".go", ".rs", ".cpp", ".c", ".h", ".cs",
    ".html", ".xml", ".ftl",
    ".sql",
    ".properties", ".yml", ".yaml",
    ".css", ".scss",
    ".md", ".txt", ".sh",
}

SKIP_DIRS = {
    "target", "build", "dist", "out", ".gradle", ".mvn",
    ".git", ".idea", ".vscode",
    "node_modules", "__pycache__",
}

SKIP_NAME = {".min.", ".map", ".lock"}

# ---------------------------------------------------------------------------

collected = []
stats     = {}
skipped   = 0

for root_dir in args.sources:
    if not os.path.isdir(root_dir):
        print(f"skip: {root_dir} (not found)")
        continue

    count = 0
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()

            if ext not in INCLUDE_EXT or any(p in fname for p in SKIP_NAME):
                skipped += 1
                continue

            path = os.path.join(root, fname)
            try:
                content = open(path, encoding="utf-8", errors="replace").read()
            except Exception:
                skipped += 1
                continue

            if len(content.strip()) < args.min_chars:
                skipped += 1
                continue

            label = os.path.relpath(path, root_dir)
            collected.append((f"{os.path.basename(root_dir)}/{label}", content))
            count += 1

    stats[root_dir] = count

# ---------------------------------------------------------------------------

os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

with open(args.output, "w", encoding="utf-8") as f:
    for label, content in collected:
        f.write(f"\n// === {label} ===\n\n")
        f.write(content)
        f.write("\n" + "=" * 80 + "\n")

size_kb = os.path.getsize(args.output) / 1024

print(f"\ncorpus written to {args.output}")
print(f"  {len(collected)} files | {size_kb:.0f} KB")
for src, n in stats.items():
    print(f"  {src:<45} {n:>4} files")
print(f"  {skipped} files skipped")

if size_kb < 500:
    print("\nnote: corpus is small — add more repos for better quality")
    print("      python prepare.py --sources data/a data/b data/c")
