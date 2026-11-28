"""Typer CLI entrypoint for ForgeAI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from forgeai import __version__
from forgeai.config import load_config
from forgeai.logging_utils import RunLogger, init_run_directories
from forgeai.schemas.common import RunMetadata

app = typer.Typer(
    name="forgeai",
    help="ForgeAI — Unattended source-grounded agent factory.",
    no_args_is_help=True,
)
console = Console()


@app.command("version")
def version_cmd() -> None:
    """Print ForgeAI version."""
    typer.echo(f"forgeai {__version__}")


@app.command("init-run")
def init_run_cmd(
    output_dir: Annotated[Path, typer.Option("--output", "-o", help="Root runs directory")] = Path("./runs"),
    run_id: Annotated[str | None, typer.Option("--run-id", help="Optional explicit run ID")] = None,
    config_file: Annotated[Path | None, typer.Option("--config", help="Optional YAML config path")] = None,
) -> None:
    """Initialize an isolated run workspace and validate configuration."""
    cfg = load_config(config_path=config_file)
    resolved_id, paths = init_run_directories(output_dir, run_id=run_id)
    logger = RunLogger(resolved_id, paths.log_file)
    meta = RunMetadata(
        run_id=resolved_id,
        provider=cfg.provider,
        model=cfg.model,
        judge_model=cfg.judge_model,
        max_iterations=cfg.max_iterations,
    )
    (paths.root / "run_metadata.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    logger.log("init", "run_initialized", payload={"root": str(paths.root)})
    console.print(f"Initialized run [bold]{resolved_id}[/bold] at {paths.root}")


@app.command("index")
def index_cmd(
    documents: Annotated[Path, typer.Option("--documents", "-d", help="Folder of source documents")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output directory for index & inventory")],
    chunk_size: Annotated[int, typer.Option("--chunk-size", help="Chunk character size")] = 700,
    chunk_overlap: Annotated[int, typer.Option("--chunk-overlap", help="Chunk character overlap")] = 100,
    use_embeddings: Annotated[bool, typer.Option("--use-embeddings/--no-embeddings", help="Build dense embeddings")] = False,
    config_file: Annotated[Path | None, typer.Option("--config", help="Optional YAML config path")] = None,
) -> None:
    """Extract, inventory, chunk, and index a document folder."""
    from forgeai.documents.pipeline import index_corpus
    from forgeai.llm import create_provider

    cfg = load_config(config_path=config_file)
    provider = create_provider(cfg) if use_embeddings else None
    inventory, manifest, _ = index_corpus(
        source_dir=documents,
        output_dir=output,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        provider=provider,
    )
    console.print(
        f"Indexed {inventory.indexed_files}/{inventory.total_files} files "
        f"into {manifest.total_chunks} chunks ({len(inventory.warnings)} warnings)."
    )


@app.command("build")
def build_cmd(
    brief: Annotated[Path, typer.Option("--brief", "-b", help="Path to brief text/markdown file")],
    documents: Annotated[Path, typer.Option("--documents", "-d", help="Folder of source documents")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Run output directory")],
    mode: Annotated[str, typer.Option("--mode", help="interactive or unattended")] = "unattended",
    max_questions: Annotated[int, typer.Option("--max-questions", help="Hard cap on intake questions (<=5)")] = 5,
    max_iterations: Annotated[int, typer.Option("--max-iterations", help="Max optimizer iterations (<=3)")] = 3,
    budget_config: Annotated[Path | None, typer.Option("--budget-config", help="Budget YAML path")] = None,
    config_file: Annotated[Path | None, typer.Option("--config", help="Config YAML path")] = None,
    no_embeddings: Annotated[bool, typer.Option("--no-embeddings", help="Use BM25 lexical retrieval only")] = False,
    retrieval_mode: Annotated[str, typer.Option("--retrieval-mode", help="hybrid or bm25")] = "hybrid",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Validate brief, documents, index, and schemas without LLM calls")] = False,
) -> None:
    """Run the full ForgeAI agent factory pipeline."""
    from forgeai.pipeline import run_factory_build

    if not brief.exists():
        raise typer.BadParameter(f"Brief file not found: {brief}", param_hint="--brief")
    if not documents.exists() or not documents.is_dir():
        raise typer.BadParameter(f"Documents folder not found: {documents}", param_hint="--documents")
    if mode.lower() not in ("interactive", "unattended"):
        raise typer.BadParameter("Mode must be 'interactive' or 'unattended'", param_hint="--mode")
    if retrieval_mode.lower() not in ("hybrid", "bm25"):
        raise typer.BadParameter("Retrieval mode must be 'hybrid' or 'bm25'", param_hint="--retrieval-mode")

    cfg = load_config(config_path=config_file, budget_config_path=budget_config)
    if no_embeddings or retrieval_mode.lower() == "bm25":
        cfg.retrieval.use_embeddings = False

    brief_text = brief.read_text(encoding="utf-8")
    callback = (lambda q: typer.prompt(q, default="")) if mode.lower() == "interactive" else None

    report = run_factory_build(
        brief_text=brief_text,
        documents_dir=documents,
        output_dir=output,
        config=cfg,
        mode=mode.lower(),
        max_questions=max(0, min(max_questions, 5)),
        max_iterations=max(0, min(max_iterations, 3)),
        answer_callback=callback,
        run_id=".",
        dry_run=dry_run,
    )
    console.print(
        f"[bold green]Build complete[/bold green] for [bold]{report.agent_name}[/bold]: "
        f"initial={report.initial_score:.3f}, final={report.final_score:.3f}, "
        f"stop_reason={report.stop_reason}"
    )


@app.command("chat")
def chat_cmd(
    agent: Annotated[Path, typer.Option("--agent", "-a", help="Path to agent_definition.yaml")],
    question: Annotated[str | None, typer.Option("--question", "-q", help="Single-turn question")] = None,
    index_dir: Annotated[Path | None, typer.Option("--index", help="Optional path to index directory")] = None,
    config_file: Annotated[Path | None, typer.Option("--config", help="Config YAML path")] = None,
) -> None:
    """Run a generated agent definition through the generic runner."""
    from forgeai.llm import create_provider
    from forgeai.runner.agent_runner import GenericAgentRunner

    if not agent.exists():
        raise typer.BadParameter(f"Agent YAML not found: {agent}", param_hint="--agent")

    cfg = load_config(config_path=config_file)
    provider = create_provider(cfg)
    runner = GenericAgentRunner.from_agent_path(agent, provider, index_dir=index_dir)

    if question is not None:
        trace = runner.ask(question)
        payload = trace.parsed_output.model_dump() if trace.parsed_output else {"error": trace.error, "raw": trace.raw_output}
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    console.print(f"Loaded [bold]{runner.definition.name}[/bold]. Type 'exit' to quit.")
    while True:
        user_q = typer.prompt("You")
        if user_q.strip().lower() in {"exit", "quit", ":q"}:
            break
        trace = runner.ask(user_q)
        if trace.parsed_output:
            typer.echo(json.dumps(trace.parsed_output.model_dump(), indent=2, ensure_ascii=False))
        else:
            typer.echo(f"[ERROR] {trace.error}")


if __name__ == "__main__":
    app()
