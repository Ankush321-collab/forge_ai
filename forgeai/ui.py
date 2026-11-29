"""Optional Streamlit UI for the ForgeAI Agent Factory and Generic Chat Runner.

Run with:
    streamlit run forgeai/ui.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from forgeai.config import load_config  # noqa: E402
from forgeai.generator.agent_gen import load_agent_definition  # noqa: E402
from forgeai.llm import create_provider  # noqa: E402
from forgeai.pipeline import run_factory_build  # noqa: E402
from forgeai.runner.agent_runner import GenericAgentRunner  # noqa: E402

UPLOAD_EXTENSIONS = ["txt", "md", "markdown", "pdf", "docx", "csv", "html", "htm", "json", "xlsx"]


def _sync_streamlit_secrets(st_module: Any) -> None:
    """Copy top-level scalar Streamlit secrets into os.environ when unset."""
    try:
        secrets = getattr(st_module, "secrets", None)
        if secrets is None:
            return
        for key in list(secrets.keys()):
            val = secrets[key]
            if isinstance(val, (str, int, float, bool)):
                s_val = str(val).strip()
                if s_val:
                    os.environ.setdefault(str(key), s_val)
    except Exception:
        # Local runs without .streamlit/secrets.toml raise when accessing st.secrets.
        return


def _save_uploaded_files(uploaded_files: list[Any], upload_dir: Path) -> Path:
    """Persist Streamlit UploadedFile objects safely into an isolated directory."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    for existing in upload_dir.iterdir():
        if existing.is_file():
            existing.unlink()
    for uf in uploaded_files:
        safe_name = Path(str(uf.name)).name
        if not safe_name:
            continue
        (upload_dir / safe_name).write_bytes(uf.getvalue())
    return upload_dir


def main() -> None:
    """Render Streamlit UI when streamlit is installed."""
    import streamlit as st

    st.set_page_config(page_title="ForgeAI — Agent Factory", layout="wide")
    _sync_streamlit_secrets(st)
    session_override = str(st.session_state.get("session_gemini_override", "") or "").strip()
    if session_override:
        os.environ["GEMINI_API_KEY"] = session_override

    st.title("ForgeAI — The Agent That Builds Agents")
    st.caption("Turn a one-paragraph brief + documents folder into a grounded, tested, self-optimizing agent.")

    tab_factory, tab_chat, tab_demos = st.tabs(
        ["Build Agent (Factory)", "Chat with Generated Agent", "Inspect Committed Demos"]
    )

    demos_root = Path("demos")
    runs_root = Path("runs")

    def _discover_sample_dirs() -> list[Path]:
        found: list[Path] = []
        if demos_root.is_dir():
            found.extend(sorted(p for p in demos_root.iterdir() if p.is_dir() and (p / "brief.md").is_file()))
        return found

    def _discover_agent_yamls() -> list[Path]:
        found: list[Path] = []
        for parent in (demos_root, runs_root):
            if parent.is_dir():
                found.extend(sorted(p / "agent_definition.yaml" for p in parent.iterdir() if p.is_dir() and (p / "agent_definition.yaml").is_file()))
        return found

    with tab_factory:
        sample_dirs = _discover_sample_dirs()
        preset_map = {str(p): p for p in sample_dirs}
        preset = st.selectbox(
            "Load Sample Brief & Corpus (Optional)",
            ["Custom", *preset_map.keys()],
        )
        default_brief = ""
        default_docs = "./incoming/documents"
        default_out = "./runs/ui_run"
        if preset in preset_map:
            chosen = preset_map[preset]
            default_brief = (chosen / "brief.md").read_text(encoding="utf-8").strip()
            default_docs = str(chosen / "documents")
            default_out = str(runs_root / f"ui_{chosen.name}")

        brief_text = st.text_area(
            "One-Paragraph Brief",
            value=default_brief,
            placeholder="Describe the assistant's purpose, audience, tone, and boundaries...",
            height=110,
        )
        c_dir1, c_dir2 = st.columns(2)
        docs_dir = c_dir1.text_input("Documents Directory", value=default_docs)
        output_dir = c_dir2.text_input("Run Output Directory", value=default_out)
        uploaded_files = st.file_uploader(
            "Or Upload Corpus Documents (optional — overrides Documents Directory when uploaded)",
            type=UPLOAD_EXTENSIONS,
            accept_multiple_files=True,
        )

        c_opt1, c_opt2, c_opt3, c_opt4, c_opt5 = st.columns(5)
        provider_choice = c_opt1.selectbox("Provider", ["gemini", "ollama", "mock"], index=0)
        max_iters = int(c_opt2.number_input("Max Iterations", min_value=0, max_value=3, value=2))
        use_tournament = c_opt3.checkbox("Prompt Tournament", value=False)
        use_bm25 = c_opt4.checkbox("BM25 Only", value=False)
        dry_run = c_opt5.checkbox(
            "Dry Run (Preview Only — Skips LLM, Evals & Scoring)",
            value=False,
            help="Validates brief and corpus indexing with zero LLM calls; produces an incomplete preview only.",
        )
        if dry_run:
            st.warning("Dry Run enabled: intake, groundability, eval generation, and scoring will be skipped.")

        if st.button("Run ForgeAI Factory", type="primary"):
            out_path = Path(output_dir)
            docs_path = (
                _save_uploaded_files(list(uploaded_files), out_path / "uploaded_documents")
                if uploaded_files
                else Path(docs_dir)
            )
            if not brief_text.strip():
                st.error("Please enter a one-paragraph brief before running.")
            elif not docs_path.exists() or not docs_path.is_dir():
                st.error(f"Documents directory not found: {docs_path}")
            else:
                cfg = load_config()
                cfg.provider = provider_choice  # type: ignore[assignment]
                if use_bm25:
                    cfg.retrieval.use_embeddings = False
                report = None
                try:
                    with st.spinner("Running ForgeAI pipeline..."):
                        report = run_factory_build(
                            brief_text=brief_text,
                            documents_dir=docs_path,
                            output_dir=out_path,
                            config=cfg,
                            max_iterations=max_iters,
                            tournament=use_tournament,
                            dry_run=dry_run,
                            run_id=".",
                        )
                except Exception as exc:
                    st.error(f"Factory build failed: {exc}")

                if report is not None:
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

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Train Score", f"{report.final_score:.3f}")
                    m2.metric(
                        "Holdout Score",
                        f"{report.holdout_score:.3f}" if report.holdout_score is not None else "n/a",
                    )
                    m3.metric("Iterations", report.iterations_completed)
                    m4.metric("Selected Tools", ", ".join(report.selected_tools) or "none")

                    report_md_path = out_path / "final_report.md"
                    if report_md_path.is_file():
                        with st.expander("Final Quality Report (Markdown)", expanded=True):
                            st.markdown(report_md_path.read_text(encoding="utf-8"))
                    with st.expander("Raw FinalReport JSON"):
                        st.json(report.model_dump())

    with tab_chat:
        agent_options = [str(p) for p in _discover_agent_yamls()]
        demo_choice = st.selectbox(
            "Select Agent Definition",
            [*agent_options, "Custom Path"],
        )
        default_agent_path = (
            "./runs/ui_run/agent_definition.yaml" if demo_choice == "Custom Path" else demo_choice
        )
        agent_path_str = st.text_input("Agent YAML Path", value=default_agent_path)
        chat_provider = st.selectbox("Chat Provider", ["gemini", "ollama", "mock"], index=0, key="chat_prov")

        agent_path = Path(agent_path_str)
        if agent_path.is_file():
            try:
                loaded_def = load_agent_definition(agent_path)
                st.info(
                    f"Loaded **{loaded_def.name}** | Tools: `{', '.join(loaded_def.tools) or 'none'}` | "
                    f"Top-K: `{loaded_def.retrieval.top_k}` | Min Score: `{loaded_def.retrieval.min_evidence_score}`"
                )
            except Exception as exc:
                st.warning(f"Could not inspect agent YAML: {exc}")
        else:
            st.warning(f"Agent YAML not found at `{agent_path_str}` — run Factory tab or pick a demo.")

        user_q = st.text_input("Question", placeholder="Ask a question supported by the corpus...")
        if st.button("Ask Agent", type="primary"):
            if not agent_path.is_file():
                st.error(f"Agent YAML not found: {agent_path_str}")
            elif not user_q.strip():
                st.error("Please enter a question.")
            else:
                cfg = load_config()
                cfg.provider = chat_provider  # type: ignore[assignment]
                trace = None
                try:
                    provider = create_provider(cfg)
                    with st.spinner("Querying agent..."):
                        runner = GenericAgentRunner.from_agent_path(agent_path, provider)
                        trace = runner.ask(user_q.strip())
                except Exception as exc:
                    st.error(f"Agent query failed: {exc}")

                if trace is not None and trace.parsed_output:
                    out = trace.parsed_output
                    if out.refusal_reason:
                        st.warning(f"**Refused:** {out.refusal_reason}")
                    st.markdown(f"### Answer\n{out.answer}")
                    c1, c2 = st.columns(2)
                    c1.write(f"**Citations:** `{out.citations}`")
                    c2.write(f"**Confidence:** `{out.confidence:.2f}` | **Tools:** `{out.tool_evidence or 'none'}`")
                    with st.expander("Retrieved Source Chunks & Trace"):
                        st.json(trace.model_dump())
                elif trace is not None:
                    st.error(trace.error or "Runner failed")

    with tab_demos:
        st.subheader("Committed End-to-End Demo Evidence")
        demo_options = [str(p) for p in _discover_sample_dirs()]
        if demo_options:
            selected_demo = st.radio("Demo Run", demo_options, horizontal=True)
            demo_dir = Path(selected_demo)
            rep_md = demo_dir / "final_report.md"
            if rep_md.is_file():
                st.markdown(rep_md.read_text(encoding="utf-8"))
            else:
                st.info(f"No report found under {selected_demo}.")
        else:
            st.info("No runs found under demos/.")

    with st.sidebar:
        st.subheader("Deployment & API Status")
        cfg_preview = load_config()
        key_lines = [
            ("Primary", bool(cfg_preview.gemini_api_key)),
            ("Backup", bool(cfg_preview.gemini_api_key_backup)),
            ("Backup 2", bool(cfg_preview.gemini_api_key_backup2)),
        ]
        for label, present in key_lines:
            st.caption(f"{label} Gemini Key: {'Configured' if present else 'Not set'}")
        override_key = st.text_input(
            "Session Gemini API Key Override (optional)",
            type="password",
            key="session_gemini_override",
            help="Optional per-session key used if no server secrets are configured.",
        )
        if override_key.strip():
            os.environ["GEMINI_API_KEY"] = override_key.strip()
        st.caption("Cloud tip: select `gemini` or `mock` (`ollama` requires a local daemon).")


if __name__ == "__main__":
    main()
