"""Optional Streamlit UI for the ForgeAI Agent Factory and Generic Chat Runner.

Run with:
    streamlit run forgeai/ui.py
"""

from __future__ import annotations

from pathlib import Path

from forgeai.config import load_config
from forgeai.llm import create_provider
from forgeai.pipeline import run_factory_build
from forgeai.runner.agent_runner import GenericAgentRunner


def main() -> None:
    """Render Streamlit UI when streamlit is installed."""
    import streamlit as st

    st.set_page_config(page_title="ForgeAI — Agent Factory", layout="wide")
    st.title("ForgeAI — The Agent That Builds Agents")

    tab_factory, tab_chat = st.tabs(["Build Agent (Factory)", "Chat with Generated Agent"])

    with tab_factory:
        brief_text = st.text_area(
            "One-Paragraph Brief",
            placeholder="Describe the assistant's purpose, audience, tone, and boundaries...",
            height=110,
        )
        docs_dir = st.text_input("Documents Directory", value="./incoming/documents")
        output_dir = st.text_input("Run Output Directory", value="./runs/ui_run")
        col1, col2, col3 = st.columns(3)
        use_tournament = col1.checkbox("Prompt Tournament", value=False)
        use_bm25 = col2.checkbox("BM25 Only (No Embeddings)", value=False)
        dry_run = col3.checkbox(
            "Dry Run (Preview Only — Skips LLM, Evals & Scoring)",
            value=False,
            help="Validates brief and corpus indexing with zero LLM calls; produces an incomplete preview only.",
        )
        if dry_run:
            st.warning("Dry Run enabled: intake, groundability, eval generation, and scoring will be skipped.")

        if st.button("Run ForgeAI Factory", type="primary"):
            cfg = load_config()
            if use_bm25:
                cfg.retrieval.use_embeddings = False
            with st.spinner("Running ForgeAI pipeline..."):
                report = run_factory_build(
                    brief_text=brief_text,
                    documents_dir=Path(docs_dir),
                    output_dir=Path(output_dir),
                    config=cfg,
                    tournament=use_tournament,
                    dry_run=dry_run,
                    run_id=".",
                )
            status_msg = (
                f"Run={report.run_status.upper()} | Quality={report.quality_status.upper()} | "
                f"{report.agent_name} | Train={report.final_score:.3f} | "
                f"Holdout={report.holdout_score if report.holdout_score is not None else 'n/a'} | {report.stop_reason}"
            )
            if report.run_status == "failed":
                st.error(status_msg)
            elif report.run_status == "completed" and report.quality_status == "passed":
                st.success(status_msg)
            else:
                st.warning(status_msg)
            st.json(report.model_dump())

    with tab_chat:
        agent_path = st.text_input("Agent YAML Path", value="./runs/ui_run/agent_definition.yaml")
        user_q = st.text_input("Question", placeholder="Ask a question supported by the corpus...")
        if st.button("Ask Agent"):
            cfg = load_config()
            provider = create_provider(cfg)
            runner = GenericAgentRunner.from_agent_path(Path(agent_path), provider)
            trace = runner.ask(user_q)
            if trace.parsed_output:
                st.json(trace.parsed_output.model_dump())
            else:
                st.error(trace.error or "Runner failed")


if __name__ == "__main__":
    main()
