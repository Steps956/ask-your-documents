import re
from collections import Counter
import streamlit as st
import ollama
from ingest import collection, ingest_file, EMBED_MODEL, SUPPORTED

CHAT_MODEL = "llama3.2:3b"

TOP_K = 5
HISTORY_TURNS = 6  # how many recent messages the bot remembers

SYSTEM = (
    "You answer questions using ONLY the numbered sources provided. "
    "The earlier conversation is given for context only (to understand "
    "follow-up questions); never take facts from it. "
    "Cite the sources you use like [1] or [2][3] right after each claim. "
    "If the sources don't contain the answer, say you couldn't find it "
    "in the documents. Do not use outside knowledge."
)

REWRITE_SYSTEM = (
    "You rewrite follow-up questions into standalone search queries. "
    "Using the conversation, replace pronouns and vague references "
    "(like 'it', 'that', 'the second one') with the specific thing they "
    "refer to. If the question is already clear on its own, return it "
    "unchanged. Reply with ONLY the rewritten question, nothing else."
)

st.set_page_config(page_title="Ask Your Documents", page_icon="📚")

if "history" not in st.session_state:
    st.session_state.history = []


def indexed_sources():
    data = collection.get(include=["metadatas"])
    return Counter(m["source"] for m in data["metadatas"])


def retrieve(question):
    q_vec = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    res = collection.query(query_embeddings=[q_vec], n_results=TOP_K)
    return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))


def generate(prompt, system=SYSTEM):
    try:
        r = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return r["message"]["content"]
    except Exception as e:
        raise Exception(
            "Couldn't reach the local model. Make sure Ollama is running "
            f"and the model is downloaded.\n\n{str(e)[:150]}"
        )


def format_history(history):
    """Recent messages as plain text. Citation numbers are removed because
    they change from answer to answer and would confuse the model."""
    lines = []
    for m in history[-HISTORY_TURNS:]:
        role = "User" if m["role"] == "user" else "Assistant"
        text = re.sub(r"\[\d+\]", "", m["content"])[:600]
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def rewrite_question(question, history):
    """Turn a follow-up like 'explain that simpler' into a standalone question."""
    if not history:
        return question
    prompt = (
        f"Conversation:\n{format_history(history)}\n\n"
        f"Follow-up question: {question}\n\nStandalone question:"
    )
    try:
        rewritten = generate(prompt, system=REWRITE_SYSTEM)
        rewritten = (rewritten or "").strip().strip('"')
        if not rewritten or len(rewritten) > 300:
            return question
        return rewritten
    except Exception:
        return question  # if rewriting fails, just search the original


def source_label(meta):
    return f"{meta['source']} - {meta.get('kind', 'page')} {meta['page']}"


def show_sources(hits):
    with st.expander("Sources"):
        for i, (doc, meta, dist) in enumerate(hits, start=1):
            st.markdown(f"**[{i}] {source_label(meta)}**")
            st.caption(doc)


# ---------- Sidebar: upload + library ----------
with st.sidebar:
    st.header("📁 Your documents")
    uploaded = st.file_uploader(
        "Upload documents", type=SUPPORTED, accept_multiple_files=True
    )

    if uploaded and st.button("Add to library", type="primary"):
        existing = indexed_sources()
        for f in uploaded:
            if f.name in existing:
                st.info(f"{f.name} is already in the library.")
                continue
            bar = st.progress(0.0, text=f"Indexing {f.name}...")
            try:
                n = ingest_file(
                    f, f.name,
                    on_progress=lambda frac, b=bar, nm=f.name: b.progress(
                        frac, text=f"Indexing {nm}..."
                    ),
                )
                bar.empty()
                if n == 0:
                    st.warning(
                        f"{f.name}: no readable text found. Scanned or "
                        "image-only files can't be read yet."
                    )
                else:
                    st.success(f"{f.name}: added ({n} chunks)")
            except Exception as e:
                bar.empty()
                st.error(f"{f.name}: failed - {str(e)[:150]}")

    st.divider()
    sources = indexed_sources()
    if sources:
        for name, count in sources.items():
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**{name}**")
            c1.caption(f"{count} chunks")
            if c2.button("🗑", key=f"del-{name}", help=f"Remove {name}"):
                collection.delete(where={"source": name})
                st.rerun()
    else:
        st.caption("No documents yet.")

    if st.session_state.history:
        st.divider()
        if st.button("Clear chat"):
            st.session_state.history = []
            st.rerun()

# ---------- Main: chat ----------
st.title("📚 Ask Your Documents")

if not indexed_sources():
    st.info("👈 Upload a document in the sidebar to get started.")
    st.stop()

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg.get("searched"):
            st.caption(f"🔎 Searched for: {msg['searched']}")
        st.write(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

question = st.chat_input("Ask a question about your documents")

if question:
    past = list(st.session_state.history)  # the conversation before this question
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        searched = question
        with st.spinner("Searching and thinking..."):
            try:
                searched = rewrite_question(question, past)
                hits = retrieve(searched)
                context = "\n\n".join(
                    f"[{i}] ({source_label(m)})\n{d}"
                    for i, (d, m, _) in enumerate(hits, start=1)
                )
                convo = format_history(past)
                prompt = (
                    (f"Earlier conversation (context only):\n{convo}\n\n" if convo else "")
                    + f"Sources:\n{context}\n\nQuestion: {question}"
                )
                answer = generate(prompt)
            except Exception as e:
                hits, answer = [], f"Something went wrong: {e}"

        changed = searched != question
        if changed:
            st.caption(f"🔎 Searched for: {searched}")
        st.write(answer)
        if hits:
            show_sources(hits)

    st.session_state.history.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": hits,
            "searched": searched if changed else None,
        }
    )