from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts = root / "artifacts"

    triples_rule = _safe_read_csv(artifacts / "triples_rule_based.csv")
    triples_ner = _safe_read_csv(artifacts / "triples_spacy_ner.csv")
    triples_all = _safe_read_csv(artifacts / "triples_normalized.csv")

    fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape in inches-ish
    fig.suptitle("From Raw Text to a Mini Knowledge Graph", fontsize=22, fontweight="bold", y=0.98)

    ax_text = fig.add_axes([0.04, 0.08, 0.58, 0.84])
    ax_text.axis("off")

    motivation = (
        "Motivation\n"
        "Building a Knowledge Graph (KG) from text helps transform unstructured narratives into structured facts\n"
        "that can be queried, visualized, and audited.\n"
    )
    methodology = (
        "Methodology\n"
        "- Corpus: short movie-plot-like sentences (JSONL)\n"
        "- Strategy A (rule-based): EntityRuler + dependency SVO patterns\n"
        "- Strategy B (baseline): spaCy pretrained NER + the same dependency patterns\n"
        "- Normalization: lowercased relations, canonicalized entity strings, duplicate removal\n"
        "- Graph: MultiDiGraph exported as GraphML (Gephi-ready)\n"
    )
    setup = (
        "Experimental setup\n"
        "- OS: Windows\n"
        "- Hardware: RTX 3050 8GB, Ryzen 5500, 16GB RAM\n"
        "- Model: en_core_web_sm (spaCy)\n"
    )
    results = (
        "Results (automatically filled if artifacts exist)\n"
        f"- Rule-based triples: {len(triples_rule)}\n"
        f"- spaCy NER triples: {len(triples_ner)}\n"
        f"- Combined triples: {len(triples_all)}\n"
    )
    conclusions = (
        "Conclusions\n"
        "Rule-based extraction is transparent and easy to audit but may miss relations outside the patterns.\n"
        "Off-the-shelf NER can generalize better on entities, while relation quality still depends on patterns.\n"
    )

    text = "\n\n".join([motivation, methodology, setup, results, conclusions])
    ax_text.text(0, 1, text, va="top", ha="left", fontsize=11, family="DejaVu Sans")

    ax_plot = fig.add_axes([0.68, 0.55, 0.29, 0.35])
    ax_plot.set_title("Triples extracted (normalized)")
    ax_plot.bar(
        ["Rule-based", "spaCy NER"],
        [len(triples_rule), len(triples_ner)],
        color=["#4C78A8", "#F58518"],
    )
    ax_plot.set_ylabel("Count")

    ax_note = fig.add_axes([0.68, 0.12, 0.29, 0.32])
    ax_note.axis("off")
    ax_note.text(
        0,
        1,
        "Manual audit\n"
        "- A CSV sample is generated in artifacts/audit_samples.csv\n"
        "- Fill YES/NO labels and recompute precision in notebook 05\n",
        va="top",
        fontsize=11,
        family="DejaVu Sans",
    )

    out_path = Path(__file__).resolve().parent / "poster.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

