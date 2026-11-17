"""Retrieval-augmented maintenance assistant (prototype).

Retrieval: TF-IDF over chunked maintenance documents (``kb/*.md`` plus any
.md/.txt you add, e.g. extracted manual text). Generation: a structured work
order filled from the model outputs and the retrieved passages. Pass
``generate_fn`` (prompt -> text) to use an LLM for the final wording instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

KB_DIR = Path(__file__).parent / "kb"


@dataclass
class Chunk:
    source: str
    text: str


def load_chunks(dirs=(KB_DIR,), max_words: int = 120) -> list[Chunk]:
    chunks = []
    for d in dirs:
        for p in sorted(Path(d).glob("*")):
            if p.suffix.lower() not in {".md", ".txt"}:
                continue
            for para in p.read_text(encoding="utf-8", errors="ignore").split("\n"):
                words = para.split()
                for i in range(0, len(words), max_words):
                    if len(words[i:i + max_words]) > 4:
                        chunks.append(Chunk(p.name, " ".join(words[i:i + max_words])))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.M = self.vec.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        s = (self.M @ self.vec.transform([query]).T).toarray().ravel()
        idx = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in idx if s[i] > 0]


FAULT_QUERIES = {
    "bearing_inner": "bearing inner race damage vibration BPFI grease replace bearing",
    "bearing_outer": "bearing outer race damage vibration BPFO grease replace bearing",
    "bearing_roller": "bearing roller element damage vibration BSF replace bearing",
    "mass_imbalance": "rotor mass imbalance vibration 1P balancing weights",
    "aero_imbalance": "aerodynamic imbalance pitch angle deviation calibrate blade",
}


def work_order(turbine: str, fault: str | None, top_sensors: list[str], rul: tuple[float, float, float] | None,
               retriever: Retriever, generate_fn: Callable[[str], str] | None = None, k: int = 4) -> str:
    query = " ".join(filter(None, [FAULT_QUERIES.get(fault or "", fault or ""), *top_sensors]))
    hits = retriever.search(query or "anomaly inspection procedure", k)
    context = "\n".join(f"[{i+1}] ({c.source}) {c.text}" for i, (c, _) in enumerate(hits))
    urgency = "UNKNOWN"
    if rul:
        lo = rul[0]
        urgency = "URGENT (<3 days)" if lo < 72 else "HIGH (<14 days)" if lo < 336 else "PLANNED"
    if generate_fn:
        prompt = (f"Write a wind turbine maintenance work order.\nTurbine: {turbine}\nSuspected fault: {fault}\n"
                  f"Top anomalous sensors (SHAP): {', '.join(top_sensors)}\nRUL 90% interval (h): {rul}\n"
                  f"Use only these references and cite them by number:\n{context}")
        return generate_fn(prompt)
    lines = [
        f"WORK ORDER — Turbine {turbine}",
        f"Suspected fault : {fault or 'unclassified SCADA anomaly'}",
        f"Evidence        : top sensors {', '.join(top_sensors) if top_sensors else 'n/a'}",
        f"RUL (90% PI)    : {'n/a' if not rul else f'{rul[1]:.0f} h  [{rul[0]:.0f}, {rul[2]:.0f}]'}",
        f"Priority        : {urgency}",
        "Relevant procedures:",
        *[f"  [{i+1}] ({c.source}) {c.text}" for i, (c, _) in enumerate(hits)],
    ]
    return "\n".join(lines)
