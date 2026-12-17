# Paper Makefile (copied from _pipeline/paper_skeleton). Targets run in order: run -> analyze -> cite -> pdf
PY ?= .venv/bin/python
.PHONY: all run analyze cite pdf clean
all: analyze cite pdf
run:      ; $(PY) code/run.py
analyze:  ; $(PY) code/analyze.py
cite:     ; $(PY) ../_pipeline/rp/verify_citations.py --check paper/refs.bib
pdf:
	cd paper && pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null && bibtex paper >/dev/null && pdflatex -interaction=nonstopmode paper.tex >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper.tex | grep -E 'Output written|Warning.*undefined' || true
arxiv: pdf
	rm -rf arxiv_upload && mkdir -p arxiv_upload/figures && cp paper/paper.tex paper/paper.bbl paper/*.tex paper/neurips_2026.sty arxiv_upload/ && cp figures/*.pdf arxiv_upload/figures/ && sed -i 's#\\graphicspath{{../figures/}}#\\graphicspath{{figures/}}#' arxiv_upload/paper.tex && cd arxiv_upload && tar czf ../arxiv_upload.tar.gz . && echo "arxiv_upload.tar.gz ready"
clean:    ; cd paper && rm -f *.aux *.log *.out *.blg *.toc
