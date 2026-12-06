#!/usr/bin/env python3
"""Render the paper's mermaid diagrams to vector PDF, for the LaTeX build.

Run from the repository (or worktree) root, with mermaid-cli installed outside the
repository (README.md, "Diagrams", says how):

    PATH=<node>/bin:$PATH CUDA_VISIBLE_DEVICES= uv run --frozen --offline --no-sync \\
        python -I -B docs/paper/latex/render_diagrams.py \\
        --mmdc <dir>/node_modules/.bin/mmdc --puppeteer-config <dir>/puppeteer.json

It finds every mermaid block that build.py typesets, using build.py's own PAPER table and
text filters (imported, so the two cannot disagree on what a block is), and renders each
with mmdc to diagrams/<draft>-<k>.pdf, the k-th diagram of docs/paper/drafts/<draft>.md.
It then writes diagrams/index.json, which gives, for each PDF, the sha256 of the block's
source text, plus the versions and the mermaid configuration used.

Why an index of hashes: build.py typesets a render only when the hash of the block it is
replacing is in the index. A diagram edited after it was rendered therefore falls back to
a placeholder box, with a warning in the build report, until this script runs again; a
stale drawing is never typeset silently.

Only the PDFs and index.json are committed. The script checks that every font in every
PDF is embedded (pdffonts), because arXiv and most printers need embedded fonts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The mermaid configuration of every render. "neutral" is mermaid's greyscale theme, which
# prints well in black and white (a diagram's own classDef colours still apply), and the
# "classic" look draws plain boxes without the default "neo" drop shadows. DejaVu Sans covers
# every symbol the diagrams use (μ, Σ₁₁, ⊙, ᵀ, θ*, ≈, →), and Chromium embeds it in the PDF.
# useMaxWidth off: the PDF keeps the drawing's natural size, and LaTeX scales it (main.tex).
# The spacing is tighter than mermaid's defaults (50, 50, 15) so that the drawings, which
# LaTeX must shrink to the text width, keep their text as large as possible. The gantt
# chart gets a larger font and a tick every 12 hours, so its axis labels do not collide.
# deterministicIds keeps the generated element ids stable between runs.
MERMAID_CONFIG = {
    "theme": "neutral",
    "look": "classic",
    "fontFamily": '"DejaVu Sans", sans-serif',
    "themeVariables": {"fontFamily": '"DejaVu Sans", sans-serif'},
    "deterministicIds": True,
    "flowchart": {"useMaxWidth": False, "nodeSpacing": 15, "rankSpacing": 20, "padding": 5},
    "state": {"useMaxWidth": False},
    "gantt": {
        "useMaxWidth": False,
        "fontSize": 13,
        "sectionFontSize": 13,
        "tickInterval": "12hour",
    },
}
# Mermaid wraps a label at its wrappingWidth (px). A narrow width makes a left-to-right
# chain shorter but its boxes taller; a wide one makes a top-down diagram less tall. Each
# diagram is rendered at every width here, and the render kept is the one whose text is
# largest once LaTeX fits it into FIT_BOX (the first, mermaid's default 120, on a tie).
WRAP_WIDTHS = (120, 200, 400)
# The box main.tex's \jepadiagramgraphic fits a drawing into, in PDF points (1/72 in):
# \linewidth (6.5 in) by 0.9\textheight (0.9 x 9 in). Keep the two in step.
FIT_BOX = (6.5 * 72, 0.9 * 9 * 72)


def mermaid_config(wrap: int) -> dict:
    """MERMAID_CONFIG with the label-wrapping width `wrap` for flowcharts and state diagrams."""
    config = json.loads(json.dumps(MERMAID_CONFIG))
    config["flowchart"]["wrappingWidth"] = wrap
    config["state"]["wrappingWidth"] = wrap
    return config


def load_build():
    """Import build.py from this folder (python -I does not put it on sys.path)."""
    spec = importlib.util.spec_from_file_location("jepa_paper_build", HERE / "build.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def collect(build) -> list[dict]:
    """Every mermaid block the build typesets, in paper order, named <draft>-<k>.pdf."""
    report = build.Report()
    renumber, _ = build.continuation_map(report)
    seen: dict[str, int] = {}
    blocks = []
    for draft in build.PAPER:
        if not (build.DRAFTS / f"{draft.file}.md").exists():
            continue
        lines, _, _ = build.paper_lines(draft, report, renumber)
        for _, _, src in build.mermaid_blocks(lines):
            seen[draft.file] = seen.get(draft.file, 0) + 1
            title = next(
                (s.split(":", 1)[1].strip() for s in src if s.strip().startswith("accTitle:")),
                "",
            )
            blocks.append(
                {
                    "pdf": f"{draft.file}-{seen[draft.file]}.pdf",
                    "draft": f"docs/paper/drafts/{draft.file}.md",
                    "line": build.source_line(draft.file, src),
                    "kind": next((s.strip().split()[0] for s in src if s.strip()), "diagram"),
                    "title": title,
                    "sha256": build.mermaid_hash(src),
                    "source": "\n".join(src),
                }
            )
    return blocks


def versions(mmdc: Path, puppeteer_config: Path) -> dict[str, str]:
    """The mermaid-cli version (mmdc --version), the mermaid package it loaded, and the
    browser named by the puppeteer configuration."""
    out = {"mermaid_cli": run([str(mmdc), "--version"]).strip()}
    for parent in mmdc.resolve().parents:
        pkg = parent / "mermaid" / "package.json"
        if parent.name == "node_modules" and pkg.exists():
            out["mermaid"] = json.loads(pkg.read_text(encoding="utf-8"))["version"]
            break
    browser = json.loads(puppeteer_config.read_text(encoding="utf-8")).get("executablePath")
    if browser:
        out["browser"] = run([browser, "--version"]).strip()
    return out


def run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed ({proc.returncode}):\n{proc.stderr}")
    return proc.stdout


def unembedded_fonts(pdf: Path) -> list[str]:
    """Fonts in `pdf` that pdffonts lists as not embedded."""
    rows = run(["pdffonts", str(pdf)]).splitlines()[2:]
    # The columns after the name are: type (one or two words), encoding, emb, sub, uni,
    # object, ID; so "emb" is the fifth field from the end.
    return [r.split()[0] for r in rows if r.split() and r.split()[-5] != "yes"]


def fit_scale(pdf: Path) -> float:
    """How much LaTeX will shrink the drawing to fit FIT_BOX (1 if it fits as it is)."""
    size = next(r for r in run(["pdfinfo", str(pdf)]).splitlines() if r.startswith("Page size:"))
    width, height = (float(x) for x in size.split()[2:5:2])
    return min(1.0, FIT_BOX[0] / width, FIT_BOX[1] / height)


def render(mmdc: Path, puppeteer_config: Path, src: str, stem: str, tmp: Path) -> tuple:
    """Render `src` at each of WRAP_WIDTHS; return (pdf, wrap, scale) of the largest text."""
    mmd = tmp / f"{stem}.mmd"
    mmd.write_text(src + "\n", encoding="utf-8")
    best = None
    for wrap in WRAP_WIDTHS:
        config = tmp / f"{stem}-{wrap}.json"
        config.write_text(json.dumps(mermaid_config(wrap)), encoding="utf-8")
        pdf = tmp / f"{stem}-{wrap}.pdf"
        run(
            [str(mmdc), "-q", "-i", str(mmd), "-o", str(pdf), "-c", str(config)]
            + ["-p", str(puppeteer_config)]
        )
        scale = fit_scale(pdf)
        if best is None or scale > best[2] + 1e-9:
            best = (pdf, wrap, scale)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mmdc", type=Path, required=True, help="the mermaid-cli binary (mmdc)")
    ap.add_argument(
        "--puppeteer-config",
        type=Path,
        required=True,
        help="puppeteer JSON naming the browser (executablePath) and its arguments",
    )
    args = ap.parse_args()

    build = load_build()
    blocks = collect(build)
    meta = versions(args.mmdc, args.puppeteer_config)
    out_dir = build.DIAGRAMS
    out_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jepa-diagrams-") as tmp:
        for b in blocks:
            stem = b["pdf"].removesuffix(".pdf")
            pdf, b["wrapping_width"], scale = render(
                args.mmdc, args.puppeteer_config, b["source"], stem, Path(tmp)
            )
            missing = unembedded_fonts(pdf)
            if missing:
                raise SystemExit(f"{b['pdf']}: fonts not embedded: {', '.join(missing)}")
            (out_dir / b["pdf"]).write_bytes(pdf.read_bytes())
            # Mermaid's 16 px labels are 12 pt in the PDF; LaTeX prints them at 12 pt x scale.
            print(
                f"{b['draft']}:{b['line']} -> {out_dir.name}/{b['pdf']} (wrap {b['wrapping_width']}"
                f" px; fitted at {scale:.2f}, 16 px labels print at {12 * scale:.1f} pt)",
                file=sys.stderr,
            )

    # A render the drafts no longer contain would sit unused: remove it with its entry.
    names = {b["pdf"] for b in blocks}
    for old in sorted(out_dir.glob("*.pdf")):
        if old.name not in names:
            old.unlink()
            print(f"removed {out_dir.name}/{old.name}: no such diagram now", file=sys.stderr)

    index = {
        "about": (
            "Written by render_diagrams.py. build.py typesets diagrams/<pdf> in place of a "
            "mermaid block only when sha256 (of the block's body, the lines between its "
            "fences joined by newlines) matches; line is the block's line at render time. "
            "Each was rendered with mermaid_config plus its wrapping_width (flowchart and state)."
        ),
        **meta,
        "mermaid_config": MERMAID_CONFIG,
        "diagrams": {
            b["pdf"]: {
                k: b[k] for k in ("draft", "line", "kind", "title", "wrapping_width", "sha256")
            }
            for b in blocks
        },
    }
    build.DIAGRAM_INDEX.write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"rendered {len(blocks)} diagram(s) with mermaid-cli {meta['mermaid_cli']} into "
        f"{out_dir.relative_to(build.ROOT)}/; index: {build.DIAGRAM_INDEX.name}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
