"""PaperTrail AI.  Run with:  streamlit run app.py"""

import logging
import re

import streamlit as st

from assistant import ask
from research.auto_ingest import find_papers, ingest_papers
from research.paper_export import paper_link, to_bibtex, to_csv


logging.basicConfig(level=logging.INFO)

MESSAGES = {
    "NOT_IN_LIBRARY": "Turn on online search to look for suitable papers.",
    "SEARCH_FAILED": "The online search did not complete, so this does not "
                     "mean that no papers exist. Try again later.",
    "NO_PAPERS_FOUND": "No relevant papers were found. No answer was written.",
    "NO_FULL_TEXT": "Papers were found, but none could be indexed in full. "
                    "No answer is written from abstracts alone.",
    "STILL_INSUFFICIENT": "The indexed text still does not support a full "
                          "answer, so none was written."
}

# Matches "I want research papers on X" and similar requests.
PAPER_REQUEST = re.compile(
    r"^\s*(?:please\s+)?"
    r"(?:(?:i\s+(?:want|need)|i\s+am\s+looking\s+for|give\s+me|show\s+me|"
    r"get\s+me|find(?:\s+me)?|list|search(?:\s+for)?)\s+)?"
    r"(?:(?:some|all|the)\s+)?(?:(?:research|reference)\s+)?"
    r"(?:papers|articles|publications)\s+"
    r"(?:on|about|related\s+to|regarding)\s+(.+?)[\s?.!]*$",
    re.I
)

st.set_page_config(page_title="PaperTrail AI", page_icon="📄")
st.title("📄 PaperTrail AI")
st.caption("Ask a research question.")

answer_tab, papers_tab = st.tabs(["Ask a question", "Find papers"])

with answer_tab:
    with st.form("ask"):
        question = st.text_input("Your question")
        discover = st.checkbox(
            "Search online and add papers if my library cannot answer",
            value=True
        )
        verify = st.checkbox("Check faithfulness (uses more quota)", value=False)
        asked = st.form_submit_button("Ask")

    if asked:
        request = PAPER_REQUEST.match(question)

        if not question.strip():
            st.warning("Type a question first.")
        elif request:
            # A list of papers is a search, not a question about passages.
            topic_wanted = request.group(1)
            st.session_state.pop("outcome", None)
            st.session_state.pop("found", None)
            try:
                with st.spinner("Searching research databases..."):
                    papers, errors = find_papers(
                        topic_wanted, per_source=30, max_results=30
                    )
                st.session_state["found"] = (topic_wanted, papers, errors)
                st.info(f"You asked for a list of papers. {len(papers)} "
                        "results are in the Find papers tab.")
            except Exception as error:
                logging.getLogger("papertrail").exception("Search failed")
                st.error(f"Search failed: {str(error)[:200]}")
        else:
            st.session_state.pop("outcome", None)

            try:
                with st.status("Working...", expanded=True) as status:
                    st.session_state["outcome"] = ask(
                        question.strip(), discover, verify, notify=st.write
                    )
                    status.update(label="Finished", state="complete")
                st.session_state["question"] = question.strip()

            except Exception as error:
                logging.getLogger("papertrail").exception("Question failed")
                if "429" in str(error) or "rate limit" in str(error).lower():
                    st.error("An API usage limit was reached. This says nothing "
                             "about whether papers exist. Try again later.")
                else:
                    st.error(f"Something went wrong: {error}")

    outcome = st.session_state.get("outcome")

    if outcome:
        st.caption(f"Question: {st.session_state['question']}")

        if "library" in outcome:
            st.subheader("Your library could not answer this at first")
            st.write(outcome["first_reason"])
            st.write("Papers in your library before this search:")
            for title in outcome["library"]:
                st.markdown(f"- {title}")

        for error in outcome["errors"]:
            source = error.split(":")[0]
            reason = ("too many requests, try again later" if "429" in error
                      else error[:200])
            st.warning(f"{source} could not be searched: {reason}")

        if outcome["papers"]:
            st.subheader("Papers found online")

            for paper in outcome["papers"]:
                with st.expander(paper.get("title") or "Untitled", expanded=True):
                    st.text(
                        f"Authors: {', '.join(paper.get('authors') or []) or '-'}\n"
                        f"Year: {paper.get('year') or '-'}\n"
                        f"DOI: {paper.get('doi') or '-'}\n"
                        f"Source: {', '.join(paper.get('sources') or [])}\n"
                        f"PDF link: {'yes' if paper.get('pdf_url') else 'no'}\n"
                        f"Status: {paper.get('status', '-')}"
                    )

        if outcome["status"] != "ANSWERED":
            st.info(MESSAGES[outcome["status"]])

        else:
            result = outcome["result"]
            st.subheader("Answer")
            st.markdown(result["answer"])

            if result.get("finish_reason") == "length":
                st.warning("The answer was cut off at the length limit.")

            report = result["citation_report"]
            st.caption(
                "Citations matching retrieved text locations: "
                f"{report['valid_citations']} of {report['total_citations']}"
            )

            if outcome.get("faithfulness"):
                check = outcome["faithfulness"]
                st.caption(
                    f"Faithfulness (model estimate): "
                    f"{check['faithfulness_score']} · {check['status']}"
                )
            if outcome.get("faithfulness_error"):
                st.warning(f"Faithfulness check failed: "
                           f"{outcome['faithfulness_error']}")

            st.subheader("Passages searched for this answer")

            for chunk in result["retrieved_chunks"]:
                title = chunk.get("paper_title") or chunk.get("title") or "Unknown"
                with st.expander(
                    f"{title} · page {chunk.get('page_number', '?')} "
                    f"· chunk {chunk.get('chunk_index', '?')}"
                ):
                    st.text(chunk.get("text", ""))

with papers_tab:
    st.write("List research papers on a topic. Nothing is downloaded "
             "unless you add a paper to your library.")

    with st.form("find"):
        topic = st.text_input("Research topic")
        wanted = st.slider("Maximum papers", 10, 50, 30, step=10)
        searching = st.form_submit_button("Find papers")

    if searching:
        if not topic.strip():
            st.warning("Type a topic first.")
        else:
            st.session_state.pop("found", None)
            try:
                with st.spinner("Searching research databases..."):
                    papers, errors = find_papers(
                        topic.strip(), per_source=wanted, max_results=wanted
                    )
                st.session_state["found"] = (topic.strip(), papers, errors)
            except Exception as error:
                logging.getLogger("papertrail").exception("Search failed")
                st.error(f"Search failed: {str(error)[:200]}")

    if "found" in st.session_state:
        topic_searched, papers, errors = st.session_state["found"]

        for error in errors:
            source = error.split(":")[0]
            st.warning(f"{source} could not be searched, so this list may "
                       "be incomplete.")

        st.subheader(f"{len(papers)} papers for: {topic_searched}")

        if papers:
            st.download_button("Download CSV (Excel)",
                               to_csv(papers).encode("utf-8-sig"),
                               "papers.csv", "text/csv")
            st.download_button("Download BibTeX", to_bibtex(papers),
                               "papers.bib", "text/plain")
            st.caption(
                "This is not every paper on the topic. For a literature "
                "review, also check Google Scholar or your field's databases."
            )

            chosen = st.multiselect(
                "Choose papers to ask questions about (up to 3)",
                range(len(papers)),
                max_selections=3,
                format_func=lambda i: f"{i + 1}. {papers[i].get('title')}"
            )

            if st.button("Add to my library", disabled=not chosen):
                selected = [papers[i] for i in chosen]

                with st.status("Adding papers...", expanded=True):
                    try:
                        ingest_papers(selected, st.write, max_added=3)
                        for paper in selected:
                            st.text(f"{paper.get('title')}: {paper['status']}")
                    except Exception as error:
                        logging.getLogger("papertrail").exception("Add failed")
                        st.error(f"Could not add papers: {str(error)[:200]}")

        for number, paper in enumerate(papers, start=1):
            title = paper.get("title") or "Untitled"
            with st.expander(f"{number}. {title} ({paper.get('year') or '-'})"):
                st.text(
                    f"Authors: {', '.join(paper.get('authors') or []) or '-'}\n"
                    f"Journal: {paper.get('journal') or '-'}\n"
                    f"Citations: {paper.get('citations') or 0}\n"
                    f"Source: {', '.join(paper.get('sources') or [])}"
                )
                st.text(paper.get("abstract") or "No abstract available.")
                link = paper_link(paper)
                if link.startswith("http"):
                    st.link_button("Open paper", link)
