from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

import networkx as nx
import pandas as pd
import spacy
from spacy.language import Language
from spacy.matcher import DependencyMatcher
from spacy.pipeline import EntityRuler


@dataclass(frozen=True)
class Triple:
    doc_id: str
    subject: str
    relation: str
    object: str
    strategy: str
    sentence: str


def load_corpus_jsonl(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append({"id": obj["id"], "text": obj["text"]})
    return pd.DataFrame(rows)


def make_nlp(model: str = "en_core_web_sm") -> Language:
    return spacy.load(model, disable=["textcat"])


def add_rule_based_entity_ruler(nlp: Language) -> None:
    """
    Simple, transparent rule-based entities for the movie-plot-like corpus.
    This is intentionally small and easy to audit/extend.
    """
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    assert isinstance(ruler, EntityRuler)

    patterns = [
        # Organizations / groups
        {"label": "ORG", "pattern": "NASA"},
        {"label": "ORG", "pattern": "Facebook"},
        {"label": "ORG", "pattern": "Hogwarts"},
        {"label": "ORG", "pattern": "White Council"},
        # Locations
        {"label": "GPE", "pattern": "Mordor"},
        {"label": "FAC", "pattern": "Pride Rock"},
        # Works / artifacts
        {"label": "WORK_OF_ART", "pattern": "One Ring"},
        {"label": "WORK_OF_ART", "pattern": "Matrix"},
        {"label": "WORK_OF_ART", "pattern": "RMS Titanic"},
    ]
    ruler.add_patterns(patterns)


def _build_dependency_matcher(nlp: Language) -> DependencyMatcher:
    matcher = DependencyMatcher(nlp.vocab)

    # Basic SVO: subject -> VERB -> object
    # Example: "Neo meets Morpheus" => (Neo, meet, Morpheus)
    svo_pattern = [
        {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"POS": "VERB"}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "subj", "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubjpass"]}}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "obj", "RIGHT_ATTRS": {"DEP": {"IN": ["dobj", "obj", "pobj", "attr", "dative"]}}},
    ]
    matcher.add("SVO", [svo_pattern])

    # "X becomes Y" => (X, become, Y) where Y is attr
    become_pattern = [
        {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"LEMMA": "become"}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "subj", "RIGHT_ATTRS": {"DEP": "nsubj"}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "attr", "RIGHT_ATTRS": {"DEP": {"IN": ["attr", "acomp", "oprd"]}}},
    ]
    matcher.add("BECOME_ATTR", [become_pattern])

    # "X learns Y from Z" (captures learn->dobj, plus optional prep 'from' pobj)
    learn_from_pattern = [
        {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"LEMMA": "learn"}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "subj", "RIGHT_ATTRS": {"DEP": "nsubj"}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "obj", "RIGHT_ATTRS": {"DEP": {"IN": ["dobj", "obj"]}}},
    ]
    matcher.add("LEARN_OBJ", [learn_from_pattern])

    return matcher


def _span_text(token) -> str:
    if token.ent_iob_ != "O":
        return token.ent_type_, token.ent_kb_id_, token.ent_id_, token.ent_iob_
    return "", "", "", ""


def _best_argument_span(token) -> str:
    """
    Prefer named entities; otherwise fall back to the token subtree.
    """
    if token.ent_iob_ != "O":
        for ent in token.doc.ents:
            if ent.start <= token.i < ent.end:
                return ent.text
        return token.text
    span = token.doc[token.left_edge.i : token.right_edge.i + 1]
    return span.text


def extract_triples_dependency(
    nlp: Language,
    df: pd.DataFrame,
    strategy: str,
) -> List[Triple]:
    matcher = _build_dependency_matcher(nlp)
    triples: List[Triple] = []

    for doc_id, text in zip(df["id"], df["text"]):
        doc = nlp(text)
        for sent in doc.sents:
            matches = matcher(sent)
            for match_id, token_ids in matches:
                label = nlp.vocab.strings[match_id]
                id_map = {k: sent[i] for k, i in zip(["verb", "subj", "obj"], token_ids[:3])}

                verb = id_map.get("verb")
                subj = id_map.get("subj")
                obj = id_map.get("obj")
                if verb is None or subj is None or obj is None:
                    continue

                subj_text = _best_argument_span(subj).strip()
                obj_text = _best_argument_span(obj).strip()
                rel_text = verb.lemma_.strip()

                if not subj_text or not obj_text or not rel_text:
                    continue
                if len(subj_text) > 80 or len(obj_text) > 80:
                    continue

                triples.append(
                    Triple(
                        doc_id=str(doc_id),
                        subject=subj_text,
                        relation=rel_text,
                        object=obj_text,
                        strategy=strategy,
                        sentence=sent.text.strip(),
                    )
                )

    # Remove trivial self-loops after raw extraction
    triples = [t for t in triples if t.subject.lower() != t.object.lower()]
    return triples


_STOP_ENTITY = {
    "he",
    "she",
    "they",
    "it",
    "him",
    "her",
    "them",
    "humanity",
    # Relative pronouns / common extraction artifacts
    "who",
    "which",
    "that",
    "this",
    "these",
    "those",
}


def normalize_entity(text: str) -> str:
    t = text.strip()
    t = re.sub(r"\s+", " ", t)
    t = t.strip(" '\".,:;()[]")
    t = re.sub(r"^(the|a|an)\s+", "", t, flags=re.IGNORECASE)
    return t


def normalize_relation(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[^a-z0-9 _-]+", "", t)
    return t


def normalize_triples(triples: Iterable[Triple]) -> pd.DataFrame:
    rows = []
    for t in triples:
        s = normalize_entity(t.subject)
        o = normalize_entity(t.object)
        r = normalize_relation(t.relation)
        if not s or not o or not r:
            continue
        if s.lower() in _STOP_ENTITY or o.lower() in _STOP_ENTITY:
            continue
        if len(s) < 2 or len(o) < 2:
            continue
        rows.append(
            {
                "doc_id": t.doc_id,
                "subject": s,
                "relation": r,
                "object": o,
                "strategy": t.strategy,
                "sentence": t.sentence,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["subject", "relation", "object", "strategy"])
    return df


def build_graph(triples_df: pd.DataFrame) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    if triples_df.empty:
        return g

    for i, (_, row) in enumerate(triples_df.iterrows()):
        s = row["subject"]
        o = row["object"]
        r = row["relation"]
        g.add_node(s, label=s)
        g.add_node(o, label=o)
        # IMPORTANT: do not key by relation only; it collapses edges across strategies.
        # Use a unique key so each extracted triple is preserved in the MultiDiGraph.
        key = f"{row.get('strategy','unknown')}|{row.get('doc_id','')}|{r}|{i}"
        g.add_edge(
            s,
            o,
            key=key,
            relation=r,
            strategy=row.get("strategy", "unknown"),
            doc_id=row.get("doc_id", ""),
        )
    return g


def export_artifacts(
    triples_rule: pd.DataFrame,
    triples_ner: pd.DataFrame,
    triples_norm: pd.DataFrame,
    graph: nx.MultiDiGraph,
    out_dir: str | Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    triples_rule.to_csv(out_dir / "triples_rule_based.csv", index=False)
    triples_ner.to_csv(out_dir / "triples_spacy_ner.csv", index=False)
    triples_norm.to_csv(out_dir / "triples_normalized.csv", index=False)

    nx.write_graphml(graph, out_dir / "kg.graphml")


def sample_for_audit(triples_df: pd.DataFrame, n: int = 50, seed: int = 7) -> pd.DataFrame:
    if triples_df.empty:
        return pd.DataFrame(columns=["subject", "relation", "object", "strategy", "sentence", "is_correct", "notes"])
    sample = triples_df.sample(n=min(n, len(triples_df)), random_state=seed).copy()
    sample["is_correct"] = ""
    sample["notes"] = ""
    return sample[
        ["subject", "relation", "object", "strategy", "sentence", "is_correct", "notes"]
    ].reset_index(drop=True)


def precision_from_audit(audit_df: pd.DataFrame) -> Tuple[Optional[float], int]:
    if audit_df.empty or "is_correct" not in audit_df.columns:
        return None, 0
    labeled = audit_df[audit_df["is_correct"].astype(str).str.lower().isin(["1", "0", "true", "false", "yes", "no"])]
    if labeled.empty:
        return None, 0
    y = labeled["is_correct"].astype(str).str.lower().map({"1": 1, "true": 1, "yes": 1, "0": 0, "false": 0, "no": 0})
    return float(y.mean()), int(len(y))

