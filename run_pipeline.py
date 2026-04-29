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
    precision_from_audit,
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

    audit_path = out_dir / "audit_samples.csv"
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
    else:
        audit = pd.DataFrame()

    # Do NOT overwrite manual labels if they exist.
    has_labels = (
        (not audit.empty)
        and ("is_correct" in audit.columns)
        and audit["is_correct"].astype(str).str.strip().ne("").any()
    )

    if not has_labels:
        audit = sample_for_audit(triples_norm, n=60, seed=7)
        audit.to_csv(audit_path, index=False)

    # Quality report: will show precision if audit is labeled.
    # (If not labeled yet, precision will be "None".)
    precision, n_labeled = precision_from_audit(audit)
    quality = "\n".join(
        [
            "## Quality audit (manual sampling)",
            "",
            f"- Total triples (combined): {len(triples_norm)}",
            f"- Audit sample size: {len(audit)}",
            f"- Labeled samples: {n_labeled}",
            f"- Precision (if labeled): {precision}",
            "",
            "### How to complete the audit",
            "1. Open `artifacts/audit_samples.csv`",
            "2. Fill `is_correct` with YES/NO and optionally add `notes`",
            "3. Re-run `run_pipeline.py` or `notebooks/05_quality_audit.ipynb` to recompute precision",
            "",
        ]
    )
    (out_dir / "quality_report.md").write_text(quality, encoding="utf-8")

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
            f"- Labeled samples: {n_labeled}",
            f"- Precision (if labeled): {precision}",
            "- Edit `artifacts/audit_samples.csv` (YES/NO) and re-run to recompute precision.",
            "",
        ]
    )
    (out_dir / "run_summary.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()

