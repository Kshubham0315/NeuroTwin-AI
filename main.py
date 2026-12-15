"""Command-line interface for NeuroTwin-AI Phase 1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.analysis.eda import EDAEngine
from src.data.acquisition import DatasetAcquirer
from src.data.dataset_registry import DatasetRegistry
from src.features.feature_pipeline import FeatureEngineeringPipeline
from src.preprocessing.pipeline import PreprocessingPipeline
from src.utils.config import PathConfig
from src.utils.logging_config import setup_logging
from src.validation.data_quality import DataQualityEngine

app = typer.Typer(
    name="neurotwin",
    help="NeuroTwin-AI Phase 1: Industrial Sensor Data Intelligence CLI.",
    no_args_is_help=True,
)
datasets_app = typer.Typer(help="Dataset discovery, acquisition, and metadata inspection.")
app.add_typer(datasets_app, name="datasets")

console = Console()


@app.callback()
def main_callback(
    log_level: str = typer.Option("INFO", "--log-level", help="Logging verbosity (DEBUG, INFO, WARNING)."),
) -> None:
    """Initialize logging and canonical workspace directories."""
    paths = PathConfig()
    paths.ensure_all()
    setup_logging(level=log_level, log_file=paths.logs_dir / "neurotwin_cli.log")


@datasets_app.command("list")
def datasets_list() -> None:
    """List all configured and locally registered datasets."""
    registry = DatasetRegistry()
    rows = registry.list_datasets_summary()

    table = Table(title="NeuroTwin-AI Dataset Registry")
    table.add_column("Dataset", style="cyan", no_wrap=True)
    table.add_column("Type", style="magenta")
    table.add_column("Local?", justify="center")
    table.add_column("Status", style="green")
    table.add_column("Records", justify="right")
    table.add_column("Cols", justify="right")
    table.add_column("License")

    for row in rows:
        table.add_row(
            row["dataset_name"],
            row["dataset_type"],
            "YES" if row["available_locally"] else "NO",
            str(row["status"]),
            f"{row['num_records']:,}" if row["num_records"] is not None else "-",
            str(row["num_columns"]) if row["num_columns"] is not None else "-",
            row["license"],
        )
    console.print(table)


@datasets_app.command("acquire")
def datasets_acquire(
    name: str = typer.Option(..., "--name", help="Dataset key (e.g., ai4i, cmapss, ims_bearing)."),
    force: bool = typer.Option(False, "--force", help="Re-download even if raw files already exist."),
    manual_file: Optional[Path] = typer.Option(None, "--manual-file", help="Path to manually downloaded file or zip."),
) -> None:
    """Acquire and register a dataset into data/raw/ and data/metadata/."""
    acquirer = DatasetAcquirer()
    try:
        entry = acquirer.acquire(name, force=force, manual_file=manual_file)
        console.print_json(entry.model_dump_json(indent=2))
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Acquisition failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@datasets_app.command("inspect")
def datasets_inspect(
    name: str = typer.Option(..., "--name", help="Dataset key (e.g., ai4i, cmapss)."),
    subset: Optional[str] = typer.Option(None, "--subset", help="Optional subset such as FD001."),
) -> None:
    """Inspect live schema, column dtypes, missing counts, and manifest metadata."""
    registry = DatasetRegistry()
    try:
        info = registry.inspect_dataset(name, subset=subset)
        console.print_json(json.dumps(info, indent=2, default=str))
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Inspect failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("eda")
def run_eda(
    dataset: str = typer.Option(..., "--dataset", help="Dataset key (e.g., ai4i, cmapss)."),
    subset: Optional[str] = typer.Option(None, "--subset", help="Optional subset such as FD001."),
    no_plots: bool = typer.Option(False, "--no-plots", help="Skip generating PNG/HTML charts."),
) -> None:
    """Run automated Exploratory Data Analysis and generate JSON, Markdown, and plots."""
    engine = EDAEngine()
    try:
        summary = engine.run(dataset, subset=subset, generate_plots=not no_plots)
        console.print(f"[bold green]EDA completed for '{dataset}'.[/bold green]")
        console.print(f"Dimensions: {summary['dimensions']['rows']:,} rows x {summary['dimensions']['columns']} cols")
        console.print(f"JSON report: {summary['json_report_path']}")
        console.print(f"Markdown report: {summary['markdown_report_path']}")
        console.print(f"Plots generated: {len(summary['plot_files'])}")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]EDA failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("validate")
def run_validate(
    dataset: str = typer.Option(..., "--dataset", help="Dataset key (e.g., ai4i, cmapss)."),
    subset: Optional[str] = typer.Option(None, "--subset", help="Optional subset such as FD001."),
) -> None:
    """Run Data Quality Intelligence checks and save JSON + Markdown reports."""
    engine = DataQualityEngine()
    try:
        report = engine.validate(dataset, subset=subset)
        console.print(f"[bold green]Validation completed for '{dataset}'.[/bold green]")
        console.print(f"Heuristic Data Quality Score: [bold]{report['heuristic_data_quality_score']} / 100[/bold]")
        console.print(f"[dim]{report['score_methodology_note']}[/dim]")
        if report["warnings"]:
            console.print("[yellow]Warnings:[/yellow]")
            for w in report["warnings"]:
                console.print(f"  - {w}")
        console.print("Recommendations:")
        for r in report["recommendations"]:
            console.print(f"  - {r}")
        console.print(f"Report saved to: {report['markdown_report_path']}")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Validation failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("preprocess")
def run_preprocess(
    dataset: str = typer.Option(..., "--dataset", help="Dataset key (e.g., ai4i, cmapss)."),
    subset: Optional[str] = typer.Option(None, "--subset", help="Optional subset such as FD001."),
    scaling: Optional[str] = typer.Option(None, "--scaling", help="Override scaler: standard, minmax, robust, none."),
    outlier_treatment: Optional[str] = typer.Option(None, "--outlier-treatment", help="Override: flag, clip, none."),
) -> None:
    """Run leakage-free sensor data preprocessing and save train/val/test parquet splits."""
    pipeline = PreprocessingPipeline()
    override = {}
    if scaling:
        override["scaling_method"] = scaling
    if outlier_treatment:
        override["outlier_treatment"] = outlier_treatment
    try:
        summary = pipeline.run(dataset, subset=subset, override_config=override or None)
        console.print(f"[bold green]Preprocessing completed for '{dataset}'.[/bold green]")
        console.print(f"Split strategy: {summary['split_strategy_used']}")
        console.print(f"Split shapes: {summary['split_shapes']}")
        console.print(f"Artifacts: {summary['artifacts']}")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Preprocessing failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("features")
def run_features(
    dataset: str = typer.Option(..., "--dataset", help="Dataset key (e.g., ai4i, cmapss)."),
    subset: Optional[str] = typer.Option(None, "--subset", help="Optional subset such as FD001."),
    use_processed_splits: bool = typer.Option(
        False,
        "--use-processed-splits",
        help="Generate features independently on processed train/val/test splits.",
    ),
) -> None:
    """Generate causal time-series and domain sensor features."""
    pipeline = FeatureEngineeringPipeline()
    try:
        summary = pipeline.run(dataset, subset=subset, use_processed_splits=use_processed_splits)
        console.print(f"[bold green]Feature engineering completed for '{dataset}'.[/bold green]")
        console.print(
            f"Shape: {summary['input_shape']['rows']}x{summary['input_shape']['columns']} -> "
            f"{summary['output_shape']['rows']}x{summary['output_shape']['columns']} "
            f"({summary['num_generated_features']} engineered features)"
        )
        console.print(f"Feature catalog: {summary['feature_catalog_md']}")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Feature generation failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("agent")
def run_agent(
    query: str = typer.Option(..., "--query", help="Natural-language query for the Data Intelligence Agent."),
    provider: Optional[str] = typer.Option(None, "--provider", help="LLM provider: groq, gemini, or auto."),
    model: Optional[str] = typer.Option(None, "--model", help="Override LLM model name."),
    json_output: bool = typer.Option(False, "--json", help="Print full structured JSON response."),
) -> None:
    """Execute a natural-language data intelligence request via the LangGraph agent."""
    from agents.data_intelligence.agent import DataIntelligenceAgent, LLMProviderConfigurationError

    agent = DataIntelligenceAgent(provider=provider, model=model)
    try:
        response = agent.run(query=query)
        if json_output:
            console.print_json(response.model_dump_json(indent=2))
        else:
            console.print(f"[bold cyan]Provider:[/bold cyan] {response.provider_used} ({response.model_used})")
            console.print(f"[bold cyan]Tools Invoked:[/bold cyan] {response.tools_invoked}")
            console.print("\n[bold green]Agent Response:[/bold green]")
            console.print(response.answer)
            if response.errors:
                console.print(f"\n[yellow]Tool Errors:[/yellow] {response.errors}")
            console.print(f"\n[dim]Execution log: {response.execution_log_path}[/dim]")
    except LLMProviderConfigurationError as exc:
        console.print(f"[bold yellow]LLM Configuration Required:[/bold yellow] {exc}")
        console.print(
            "Tip: Copy .env.example to .env and set GROQ_API_KEY or GEMINI_API_KEY. "
            "All non-LLM Phase 1 commands (datasets, eda, validate, preprocess, features) work offline."
        )
        raise typer.Exit(code=2) from exc
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Agent execution failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
