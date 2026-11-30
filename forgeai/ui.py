"""Optional Streamlit UI for the ForgeAI Agent Factory and Generic Chat Runner.

Run with:
    streamlit run forgeai/ui.py
"""

from __future__ import annotations

import html
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from forgeai.config import load_config  # noqa: E402
from forgeai.generator.agent_gen import load_agent_definition  # noqa: E402
from forgeai.llm import create_provider  # noqa: E402
from forgeai.pipeline import run_factory_build  # noqa: E402
from forgeai.runner.agent_runner import GenericAgentRunner  # noqa: E402

UPLOAD_EXTENSIONS = ["txt", "md", "markdown", "pdf", "docx", "csv", "html", "htm", "json", "xlsx"]

_STAGE_PROGRESS: dict[str, tuple[float, str]] = {
    "phase0": (0.05, "Phase 0: Workspace & Run Init"),
    "phase1": (0.15, "Phase 1: Document Extraction & Indexing"),
    "phase2": (0.30, "Phase 2: Intake Requirements"),
    "phase3": (0.42, "Phase 3: Groundability Guard"),
    "phase4": (0.55, "Phase 4: Agent & Prompt Generation"),
    "phase6": (0.68, "Phase 6: Eval Suite Generation"),
    "phase7": (0.78, "Phase 7: Baseline Evaluation (Iter 0)"),
    "phase8": (0.90, "Phase 8: Critic-Optimizer & Holdout"),
    "reporting": (1.00, "Phase 9: Final Report & Artifacts"),
    "dry_run": (1.00, "Dry Run Preview Complete"),
}


def _stage_status_info(record: dict[str, Any]) -> tuple[float, str]:
    """Return (progress_fraction, human_label) for a structured pipeline log record."""
    stage = str(record.get("stage", "pipeline"))
    event = str(record.get("event", ""))
    for prefix, info in _STAGE_PROGRESS.items():
        if stage.startswith(prefix):
            progress, title = info
            if event == "stage_failed":
                return progress, f"{title} — FAILED"
            return progress, f"{title} ({event})"
    return 0.80 if stage == "runner" else 0.50, f"{stage} ({event})"


def _format_log_line(record: dict[str, Any]) -> str:
    """Format one JSONL log record into a single readable log line."""
    ts = str(record.get("timestamp", ""))
    short_ts = ts[11:19] if len(ts) >= 19 else ts
    stage = str(record.get("stage", "?")).upper()
    event = str(record.get("event", "?"))
    iteration = record.get("iteration")
    iter_part = f" | iter={iteration}" if iteration is not None else ""
    payload = record.get("payload") or {}
    payload_str = f" | {json.dumps(payload, ensure_ascii=False)}" if payload else ""
    if len(payload_str) > 220:
        payload_str = payload_str[:217] + "..."
    return f"[{short_ts}] {stage}{iter_part} | {event}{payload_str}"


def _load_events_jsonl(log_file: Path, limit: int = 200) -> list[dict[str, Any]]:
    """Read structured JSONL events from disk safely, returning up to the latest `limit` entries."""
    if not log_file.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    return events[-limit:] if limit > 0 else events


def _event_color(event_name: str) -> str:
    """Return hex color for a pipeline log event token."""
    lower = event_name.lower()
    if any(k in lower for k in ("fail", "error", "rolled_back", "empty", "exhausted")):
        return "#f85149"
    if any(k in lower for k in ("started", "recheck", "warn")):
        return "#d29922"
    if any(
        k in lower
        for k in (
            "completed",
            "passed",
            "indexed",
            "extracted",
            "checked",
            "accepted",
            "scored",
            "generated",
            "built",
        )
    ):
        return "#3fb950"
    return "#e6edf3"


def _render_mac_terminal(
    events: list[dict[str, Any]],
    *,
    title: str = "forgeai — pipeline-logs — zsh",
    status_label: str = "IDLE",
    is_live: bool = False,
    empty_hint: str = "Waiting for pipeline events... Click 'Run ForgeAI Factory' to start streaming.",
) -> str:
    """Build an HTML/CSS macOS Terminal window rendering structured pipeline log lines."""
    badge_color = "#3fb950" if is_live or "COMPLETE" in status_label else ("#f85149" if "FAIL" in status_label or "ERROR" in status_label else "#8b949e")
    badge_bg = "rgba(63, 185, 80, 0.14)" if badge_color == "#3fb950" else ("rgba(248, 81, 73, 0.14)" if badge_color == "#f85149" else "rgba(139, 148, 158, 0.14)")

    rows: list[str] = []
    if not events:
        rows.append(
            "<div style='margin-bottom:4px;'>"
            "<span style='color:#3fb950;'>forgeai@cloud</span>"
            "<span style='color:#8b949e;'>:</span>"
            "<span style='color:#58a6ff;'>~/factory</span>"
            "<span style='color:#8b949e;'> % </span>"
            "<span style='color:#e6edf3;'>tail -f logs/events.jsonl</span>"
            "</div>"
            f"<div style='color:#6e7681;font-style:italic;'># {html.escape(empty_hint)}</div>"
        )
    else:
        for ev in events:
            ts = str(ev.get("timestamp", ""))
            short_ts = html.escape(ts[11:19] if len(ts) >= 19 else ts)
            stage = html.escape(str(ev.get("stage", "?")).upper())
            event_raw = str(ev.get("event", "?"))
            event_esc = html.escape(event_raw)
            ev_color = _event_color(event_raw)
            iteration = ev.get("iteration")
            iter_html = (
                f" <span style='color:#d2a8ff;'>[iter={html.escape(str(iteration))}]</span>"
                if iteration is not None
                else ""
            )
            payload = ev.get("payload") or {}
            payload_html = ""
            if payload:
                raw_p = json.dumps(payload, ensure_ascii=False)
                if len(raw_p) > 200:
                    raw_p = raw_p[:197] + "..."
                payload_html = f" <span style='color:#8b949e;'>{html.escape(raw_p)}</span>"

            rows.append(
                "<div style='margin:2px 0;white-space:pre-wrap;word-break:break-word;'>"
                f"<span style='color:#6e7681;'>[{short_ts}]</span> "
                f"<span style='color:#58a6ff;font-weight:600;'>{stage}</span>"
                f"{iter_html} "
                f"<span style='color:{ev_color};font-weight:600;'>{event_esc}</span>"
                f"{payload_html}"
                "</div>"
            )

    body_html = "".join(rows)
    return (
        "<div style='border:1px solid #30363d;border-radius:12px;overflow:hidden;"
        "background:#0d1117;box-shadow:0 12px 30px rgba(0,0,0,0.45);margin:6px 0 12px 0;'>"
        "<div style='display:flex;align-items:center;justify-content:space-between;"
        "background:linear-gradient(180deg,#21262d 0%,#161b22 100%);"
        "padding:9px 14px;border-bottom:1px solid #30363d;'>"
        "<div style='display:flex;align-items:center;gap:7px;'>"
        "<span style='width:12px;height:12px;border-radius:50%;background:#ff5f56;display:inline-block;'></span>"
        "<span style='width:12px;height:12px;border-radius:50%;background:#ffbd2e;display:inline-block;'></span>"
        "<span style='width:12px;height:12px;border-radius:50%;background:#27c93f;display:inline-block;'></span>"
        "</div>"
        "<div style='color:#c9d1d9;font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;"
        f"font-size:12px;font-weight:600;letter-spacing:0.2px;'>{html.escape(title)}</div>"
        f"<div style='font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;"
        f"font-size:11px;font-weight:700;color:{badge_color};background:{badge_bg};"
        f"border:1px solid {badge_color};border-radius:999px;padding:2px 9px;'>"
        f"● {html.escape(status_label)}</div>"
        "</div>"
        "<div style='max-height:340px;overflow-y:auto;padding:12px 16px;"
        "display:flex;flex-direction:column-reverse;background:#0d1117;'>"
        "<div style='font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;"
        f"font-size:12.5px;line-height:1.55;color:#e6edf3;'>{body_html}</div>"
        "</div>"
        "</div>"
    )


def _filter_events(events: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    """Filter structured log events for UI inspection."""
    if mode == "Pipeline Stages Only":
        return [e for e in events if str(e.get("stage", "")) != "runner"]
    if mode == "Agent Runner Traces":
        return [e for e in events if str(e.get("stage", "")) == "runner"]
    if mode == "Failures & Rollbacks":
        return [
            e
            for e in events
            if any(k in str(e.get("event", "")) for k in ("fail", "error", "rolled_back", "empty", "exhausted"))
        ]
    return events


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

        just_ran_events: list[dict[str, Any]] | None = None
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
                live_events: list[dict[str, Any]] = []
                live_lock = threading.Lock()
                main_thread = threading.main_thread()

                with st.status("Running ForgeAI pipeline...", expanded=True) as live_status:
                    live_stage_slot = st.empty()
                    live_progress = st.progress(0.0)
                    live_logs_slot = st.empty()

                    live_logs_slot.markdown(
                        _render_mac_terminal(
                            [],
                            title=f"forgeai — {out_path.name} — live",
                            status_label="LIVE",
                            is_live=True,
                        ),
                        unsafe_allow_html=True,
                    )

                    def _render_live_logs(
                        latest: dict[str, Any],
                        snapshot: list[dict[str, Any]],
                        *,
                        status_label: str = "LIVE",
                        is_live: bool = True,
                    ) -> None:
                        pct, label = _stage_status_info(latest)
                        if is_live:
                            live_status.update(label=f"Running: {label}", state="running")
                        live_stage_slot.markdown(f"**Current Stage:** `{label}` | **Events:** `{len(snapshot)}`")
                        live_progress.progress(min(max(pct, 0.0), 1.0))
                        live_logs_slot.markdown(
                            _render_mac_terminal(
                                snapshot[-60:],
                                title=f"forgeai — {out_path.name} — live",
                                status_label=status_label,
                                is_live=is_live,
                            ),
                            unsafe_allow_html=True,
                        )

                    def _on_pipeline_event(record: dict[str, Any]) -> None:
                        with live_lock:
                            live_events.append(record)
                            snapshot = list(live_events)
                        if threading.current_thread() is main_thread:
                            _render_live_logs(record, snapshot)

                    try:
                        report = run_factory_build(
                            brief_text=brief_text,
                            documents_dir=docs_path,
                            output_dir=out_path,
                            config=cfg,
                            max_iterations=max_iters,
                            tournament=use_tournament,
                            dry_run=dry_run,
                            run_id=".",
                            event_callback=_on_pipeline_event,
                        )
                        with live_lock:
                            final_snapshot = list(live_events)
                        final_state: Literal["complete", "error"] = (
                            "error" if report.run_status == "failed" else "complete"
                        )
                        if final_snapshot:
                            _render_live_logs(
                                final_snapshot[-1],
                                final_snapshot,
                                status_label="ERROR" if final_state == "error" else "COMPLETE",
                                is_live=False,
                            )
                        live_progress.progress(1.0)
                        live_status.update(
                            label=f"Pipeline {report.run_status.upper()} ({len(final_snapshot)} events)",
                            state=final_state,
                            expanded=False,
                        )
                    except Exception as exc:
                        with live_lock:
                            final_snapshot = list(live_events)
                        if final_snapshot:
                            _render_live_logs(
                                final_snapshot[-1],
                                final_snapshot,
                                status_label="FAILED",
                                is_live=False,
                            )
                        live_status.update(label=f"Pipeline Failed: {exc}", state="error", expanded=True)
                        st.error(f"Factory build failed: {exc}")

                just_ran_events = list(live_events)
                st.session_state["last_factory_logs"] = just_ran_events
                st.session_state["last_factory_log_dir"] = str(out_path)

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

        st.divider()
        st.subheader("Pipeline Logs & Status")
        active_log_file = Path(output_dir) / "logs" / "events.jsonl"
        if just_ran_events is not None:
            stored_events = just_ran_events
        elif active_log_file.is_file():
            stored_events = _load_events_jsonl(active_log_file, limit=250)
        elif st.session_state.get("last_factory_log_dir") == str(Path(output_dir)):
            stored_events = list(st.session_state.get("last_factory_logs", []))
        else:
            stored_events = []

        error_count = len(_filter_events(stored_events, "Failures & Rollbacks"))
        latest_label = _stage_status_info(stored_events[-1])[1] if stored_events else "Idle — no events yet"
        log_status_label = "Active / Saved" if active_log_file.is_file() else ("In-Memory" if stored_events else "No logs yet")

        ls1, ls2, ls3, ls4 = st.columns(4)
        ls1.metric("Logs Status", log_status_label)
        ls2.metric("Events Logged", len(stored_events))
        ls3.metric("Errors / Rollbacks", error_count)
        ls4.metric("Latest Stage", latest_label.split(" (", 1)[0])

        lc1, lc2, lc3 = st.columns([3, 1, 1])
        log_filter = lc1.selectbox(
            "Filter Pipeline Logs",
            ["All Events", "Pipeline Stages Only", "Agent Runner Traces", "Failures & Rollbacks"],
            key="factory_log_filter",
        )
        lc2.write("")
        if lc2.button("Refresh Logs", key="refresh_factory_logs"):
            st.rerun()
        if active_log_file.is_file():
            lc3.write("")
            lc3.download_button(
                "Download JSONL",
                data=active_log_file.read_bytes(),
                file_name="events.jsonl",
                mime="application/x-ndjson",
                key="download_factory_logs",
            )

        filtered_events = _filter_events(stored_events, log_filter)
        term_status = (
            "ERROR"
            if error_count > 0
            else ("COMPLETE" if stored_events else "IDLE")
        )
        if filtered_events:
            st.caption(f"Source: `{active_log_file}` | Showing {len(filtered_events[-100:])} of {len(filtered_events)} matching events")
        else:
            st.caption(f"Source: `{active_log_file}` | No matching events yet")
        st.markdown(
            _render_mac_terminal(
                filtered_events[-100:],
                title=f"forgeai — {Path(output_dir).name or 'run'} — zsh",
                status_label=term_status,
                is_live=False,
            ),
            unsafe_allow_html=True,
        )
        if filtered_events:
            with st.expander("Raw Log Text (Copy)"):
                st.code("\n".join(_format_log_line(ev) for ev in filtered_events[-100:]), language="log")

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
            demo_log_file = demo_dir / "logs" / "events.jsonl"
            demo_events = _load_events_jsonl(demo_log_file, limit=250)
            with st.expander(f"Demo Pipeline Logs ({len(demo_events)} events)"):
                if demo_events:
                    st.caption(f"Log file: `{demo_log_file}` | Latest: `{_stage_status_info(demo_events[-1])[1]}`")
                    st.markdown(
                        _render_mac_terminal(
                            demo_events[-100:],
                            title=f"forgeai — {demo_dir.name} — zsh",
                            status_label="COMPLETE",
                            is_live=False,
                        ),
                        unsafe_allow_html=True,
                    )
                else:
                    st.info(f"No logs found under {demo_log_file}.")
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
