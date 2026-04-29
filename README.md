## Mini Knowledge Graph Pipeline (Rule-based + spaCy baseline)

This repository implements a complete mini Knowledge Graph (KG) pipeline from a domain corpus:
entity extraction, relation extraction, triple normalization, and graph construction.

The project includes two comparable extraction strategies:

- **Strategy A (rule-based)**: rule-based entity extraction (EntityRuler) + dependency-based relation patterns.
- **Strategy B (off-the-shelf baseline)**: spaCy NER (pretrained model) + the same relation patterns.

All notebooks, reports, and audit notes are in **English**.

## Setup (Windows / PowerShell)

Install **Python 3.11+** first (make sure it is added to PATH).

Create and activate a virtual environment (recommended), then install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## How to run

To generate all artifacts without opening notebooks:

```bash
python run_pipeline.py
python poster/make_poster.py
```

Open the notebooks in order:

- `notebooks/01_corpus_and_preprocessing.ipynb`
- `notebooks/02_extraction_rule_based.ipynb`
- `notebooks/03_extraction_spacy_ner_baseline.ipynb`
- `notebooks/04_normalization_and_graph_build.ipynb`
- `notebooks/05_quality_audit.ipynb`

Outputs are written to `artifacts/`:

- `triples_rule_based.csv`
- `triples_spacy_ner.csv`
- `triples_normalized.csv`
- `kg.graphml`
- `audit_samples.csv`
- `quality_report.md`

## Notes

- The corpus lives in `data/corpus.jsonl`.
- The graph is exported as GraphML for easy use in Gephi.
