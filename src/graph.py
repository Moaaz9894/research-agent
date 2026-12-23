"""LangGraph: draft -> verify -> revise (at most MAX_ROUNDS) -> report.

CLI:  python -m src.graph "your question"   (after src.ingest)
"""
import argparse
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from qdrant_client import QdrantClient

from src import drafter, verifier
from src.arxiv_client import DATA_DIR
from src.ingest import Chunk
from src.retriever import retrieve

MAX_ROUNDS = 2


class State(TypedDict, total=False):
    question: str
    chunks: dict[str, Chunk]
    claims: list[drafter.Claim]
    verdicts: list[verifier.Verdict]
    first_statuses: list[str]   # before revision, used by the evaluation
    rounds: int


def draft_node(state: State) -> State:
    return {"claims": drafter.draft(state["question"], list(state["chunks"].values())),
            "rounds": 0}


def verify_node(state: State) -> State:
    old = state.get("verdicts", [])
    verdicts = [old[i] if i < len(old) and old[i].status == "supported"
                else verifier.verify(c, state["chunks"])
                for i, c in enumerate(state["claims"])]
    update: State = {"verdicts": verdicts}
    if "first_statuses" not in state:
        update["first_statuses"] = [v.status for v in verdicts]
    return update


def revise_node(state: State) -> State:
    claims, verdicts = [], []
    for claim, verdict in zip(state["claims"], state["verdicts"]):
        if verdict.status != "supported":
            cited = [state["chunks"][i] for i in claim.chunk_ids if i in state["chunks"]]
            claim = drafter.rewrite(claim, verdict.reason,
                                    cited or list(state["chunks"].values()))
        if claim:
            claims.append(claim)
            verdicts.append(verdict)
    return {"claims": claims, "verdicts": verdicts, "rounds": state["rounds"] + 1}


def needs_revision(state: State) -> str:
    failed = any(v.status != "supported" for v in state["verdicts"])
    return "revise" if failed and state["rounds"] < MAX_ROUNDS else END


def build_graph():
    graph = StateGraph(State)
    graph.add_node("draft", draft_node)
    graph.add_node("verify", verify_node)
    graph.add_node("revise", revise_node)
    graph.add_edge(START, "draft")
    graph.add_edge("draft", "verify")
    graph.add_conditional_edges("verify", needs_revision, ["revise", END])
    graph.add_edge("revise", "verify")
    return graph.compile()


def answer(question: str, qdrant: QdrantClient) -> str:
    chunks = {c.chunk_id: c for c, _ in retrieve(question, qdrant, k=8)}
    state = build_graph().invoke({"question": question, "chunks": chunks})
    lines, removed = [], 0
    for claim, v in zip(state["claims"], state["verdicts"]):
        if v.status == "unsupported":
            removed += 1
            continue
        cites = ", ".join(f"{state['chunks'][i].title}, p. {state['chunks'][i].page}"
                          for i in claim.chunk_ids if i in state["chunks"])
        lines.append(f"- **[{v.status}]** {claim.text}\n  - Source: {cites}\n"
                     f"  - Evidence: \"{v.evidence_quote}\"")
    if not lines:
        return "No claim could be supported by the retrieved text."
    return "\n".join(lines) + f"\n\nRemoved as unsupported: {removed}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    args = parser.parse_args()
    qdrant = QdrantClient(path=str(DATA_DIR / "qdrant"))
    try:
        print(answer(args.question, qdrant).encode("ascii", "replace").decode())
    finally:
        qdrant.close()


if __name__ == "__main__":
    main()
