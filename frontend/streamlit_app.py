import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

VERDICT_STYLE = {
    "SUPPORTED": ("✅", "Grounded in retrieved evidence"),
    "CONTRADICTED": ("⛔", "Conflicts with retrieved evidence"),
    "UNSUPPORTED": ("⚠️", "Not settled by retrieved evidence"),
}

st.set_page_config(page_title="VeriMind", page_icon="🔍", layout="wide")
st.title("VeriMind")
st.caption("Multi-agent RAG with a self-validation layer and controlled abstention.")


def api_get(path: str) -> dict:
    return httpx.get(f"{API_URL}{path}", timeout=30.0).raise_for_status().json()


class ApiError(Exception):
    pass


def api_post(path: str, payload: dict, timeout: float) -> dict:
    try:
        response = httpx.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    except httpx.HTTPError as exc:
        raise ApiError(f"Backend unreachable at {API_URL}: {exc}") from exc
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(f"{response.status_code}: {detail}")
    return response.json()


with st.sidebar:
    st.subheader("Corpus")
    try:
        health = api_get("/health")
        st.metric("Indexed chunks", health["chunk_count"])
    except httpx.HTTPError:
        st.error(f"Backend unreachable at {API_URL}")

    uploaded = st.file_uploader(
        "Add documents", type=["md", "txt"], accept_multiple_files=True
    )
    if uploaded and st.button("Index files", use_container_width=True):
        documents = [
            {"source": f.name, "text": f.read().decode("utf-8")} for f in uploaded
        ]
        try:
            result = api_post("/ingest", {"documents": documents}, timeout=300.0)
        except ApiError as exc:
            st.error(str(exc))
        else:
            st.success(f"Indexed {result['chunks_written']} chunk(s).")
            st.rerun()

    top_k = st.slider("Passages retrieved", 3, 15, 6)

question = st.text_input(
    "Question", placeholder="When must antibiotics be given in the sepsis bundle?"
)

if st.button("Ask", type="primary", disabled=not question):
    with st.spinner("Planning, retrieving, drafting, validating…"):
        try:
            st.session_state["result"] = api_post(
                "/ask", {"question": question, "top_k": top_k}, timeout=600.0
            )
        except ApiError as exc:
            st.session_state.pop("result", None)
            st.error(str(exc))

result = st.session_state.get("result")
if result:
    if result["abstained"]:
        st.warning(f"**Abstained.** {result['abstention_reason']}")
        st.write(result["answer"])
    else:
        st.success(f"Validated answer · confidence {result['confidence']:.2f}")
        st.markdown(result["answer"])

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Claim validation")
        for claim in result["claims"]:
            icon, meaning = VERDICT_STYLE[claim["verdict"]]
            with st.expander(
                f"{icon} {claim['text']}  ·  {claim['confidence']:.2f}", expanded=False
            ):
                st.caption(meaning)
                st.write(claim["rationale"])
                if claim["cited_evidence_ids"]:
                    st.caption("Cited: " + ", ".join(claim["cited_evidence_ids"]))
                if claim["contradicting_evidence_ids"]:
                    st.error(
                        "Contradicted by: "
                        + ", ".join(claim["contradicting_evidence_ids"])
                    )

    with right:
        st.subheader("Pipeline trace")
        for step in result["trace"]:
            st.text(step)
        st.caption(f"Refinement rounds: {result['refinement_rounds']}")

        st.subheader("Sub-questions")
        for sub in result["sub_questions"]:
            st.markdown(f"- {sub}")

    st.subheader("Retrieved evidence")
    for item in result["evidence"]:
        with st.expander(
            f"[{item['id']}] {item['source']} · chunk {item['chunk_index']} · "
            f"score {item['score']:.3f}"
        ):
            st.write(item["text"])
