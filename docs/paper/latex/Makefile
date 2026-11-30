# Build the paper PDF from the markdown drafts.
#
#   make                      # every branch alternative, boxed; title T1
#   make BRANCH=B3            # one outcome branch's text only
#   make BRANCH=B1,B5         # co-occurring branches (B5 and B7 can join another)
#   make md                   # only run build.py (markdown -> build/*.tex)
#   make clean                # delete build/
#
# Two steps, in order:
#   1. build.py converts docs/paper/drafts/*.md into build/*.tex (pandoc does the
#      markdown; build.py does the project conventions around it);
#   2. latexmk runs pdflatex and bibtex as many times as the cross-references and the
#      citations need, and writes build/main.pdf.
# The Python step runs in the project's uv environment (stdlib only, no CUDA), niced,
# from the repository root, as the project rules require.

BRANCH ?= all
# The title is T1 under every outcome (ruling 1 of 2026-11-30); build.py accepts no other.
TITLE  ?= T1
ROOT   := $(abspath ../../..)
PY     := cd $(ROOT) && CUDA_VISIBLE_DEVICES= nice -n 10 uv run --frozen --offline --no-sync python -I -B
LATEXMK := nice -n 10 latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: all md pdf clean FORCE

all: pdf

md:
	$(PY) docs/paper/latex/build.py --branch $(BRANCH) --title $(TITLE)

# build.py always runs (the drafts change under it); latexmk then rebuilds only if a
# .tex it reads changed.
pdf: md
	$(LATEXMK) main.tex
	@echo "PDF: $(CURDIR)/build/main.pdf"

clean:
	rm -rf build
