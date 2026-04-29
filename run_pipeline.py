from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.kg_pipeline import (
    add_rule_based_entity_ruler,
    build_graph,
    export_artifacts,
    extract_triples_dependency,
    load_corpus_jsonl,
    make_nlp,
    normalize_triples,
    sample_for_audit,
)


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "corpus.jsonl"
    out_dir = root / "artifacts"

    df = load_corpus_jsonl(data_path)

    nlp_rule = make_nlp("en_core_web_sm")
    add_rule_based_entity_ruler(nlp_rule)
    triples_rule = normalize_triples(extract_triples_dependency(nlp_rule, df, "rule_based"))

    nlp_ner = make_nlp("en_core_web_sm")
    triples_ner = normalize_triples(extract_triples_dependency(nlp_ner, df, "spacy_ner"))

    triples_norm = pd.concat([triples_rule, triples_ner], ignore_index=True)
    g = build_graph(triples_norm)

    export_artifacts(triples_rule, triples_ner, triples_norm, g, out_dir)

    audit = sample_for_audit(triples_norm, n=60, seed=7)
    audit.to_csv(out_dir / "audit_samples.csv", index=False)

    # Basic run summary (English)
    summary = "\n".join(
        [
            "## Pipeline run summary",
            "",
            f"- Documents: {len(df)}",
            f"- Rule-based triples: {len(triples_rule)}",
            f"- spaCy NER triples: {len(triples_ner)}",
            f"- Combined triples: {len(triples_norm)}",
            f"- Graph nodes: {g.number_of_nodes()}",
            f"- Graph edges: {g.number_of_edges()}",
            "",
            "### Manual audit",
            "- `audit_samples.csv` was generated with empty `is_correct` / `notes` columns.",
            "- Fill labels (YES/NO) and compute precision in `notebooks/05_quality_audit.ipynb`.",
            "",
        ]
    )
    (out_dir / "run_summary.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()

