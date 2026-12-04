# Timelines da revisão bibliográfica

Um slide por Tag do Notion (Studies Database): os 6 artigos não-review mais citados + todos os reviews da tag.

```bash
pip install python-pptx
python3 fetch_citations.py   # papers.tsv -> citations.tsv (Crossref)
python3 build_timeline.py    # citations.tsv -> timelines.pptx  (ou: build_timeline.py MW BI)
```

- `papers.tsv`: exportado do Notion (id da página, ano, tags, DOI, título, 1º autor).
  Códigos: MW Movie-Watching, BI Brain Inference, BM Brain Maping, DS Dataset, RV Review,
  MC Mathematics and Computation, NE Neuroesthetic, ML Multi-level analyzes, PM Precision Medicine, BF Brain Forecasting.
- Coluna opcional `quote` em `citations.tsv` aparece no cartão.
- Citações = Crossref `is-referenced-by-count` (menor que o Google Scholar, mas consistente para ranquear).
