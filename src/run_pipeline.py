"""Run the forensic pipeline stages in order with one command.

Each stage runs as its own process from the project folder, so memory
is released between stages. The run stops at the first failed stage,
and every run is logged with the code version that produced it.

Stages run offline: model libraries may not contact Hugging Face, so
only models already on this computer are used. Pass --allow-online
only to download a model for the first time.

Examples:
    python -m src.run_pipeline --list
    python -m src.run_pipeline
    python -m src.run_pipeline --from entities
    python -m src.run_pipeline --only timeline,semantic_index
    python -m src.run_pipeline --with-photos
"""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_LOG_DIRECTORY = (
    PROJECT_ROOT
    / "outputs"
    / "pipeline_runs"
)

PHOTO_SOURCE_ROOT = "evidence/Photo data"

DISAMBIGUATED_STORE = "outputs/entity_store_disambiguated.json"

OFFLINE_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


@dataclass(frozen=True)
class Stage:
    """One pipeline step: a module run with python -m."""

    name: str
    group: str
    module: str
    arguments: tuple[str, ...] = ()
    # Project-relative paths, used to check the stage order.
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()


STAGES = (
    # Ingestion: evidence files into JSON records.
    Stage(
        name="corpus_inventory",
        group="ingest",
        module="src.ingestion.documents.corpus_inventory",
        inputs=("evidence/source_files",),
        outputs=("outputs/corpus_inventory/pdf_page_inventory.csv",),
    ),
    Stage(
        name="extraction_router",
        group="ingest",
        module="src.ingestion.documents.extraction_router",
        inputs=("outputs/corpus_inventory/pdf_page_inventory.csv",),
        outputs=("outputs/corpus_inventory/extraction_routing_plan.csv",),
    ),
    Stage(
        name="corpus_ingest",
        group="ingest",
        module="src.ingestion.documents.corpus_ingest",
        inputs=(
            "evidence/source_files",
            "outputs/corpus_inventory/extraction_routing_plan.csv",
        ),
        outputs=("outputs/source_documents",),
    ),
    # Adds reviewer comments and highlights to the PDF records.
    Stage(
        name="pdf_annotations",
        group="ingest",
        module="src.ingestion.documents.pdf_annotation_reader",
        inputs=(
            "evidence/source_files",
            "outputs/source_documents",
        ),
        outputs=("outputs/source_documents",),
    ),
    Stage(
        name="docx_documents",
        group="ingest",
        module="src.ingestion.documents.docx_reader",
        inputs=("evidence/source_files",),
        outputs=("outputs/source_documents",),
    ),
    Stage(
        name="legacy_documents",
        group="ingest",
        module="src.ingestion.documents.legacy_document_reader",
        inputs=("evidence/source_files",),
        outputs=("outputs/source_documents",),
    ),
    Stage(
        name="image_text",
        group="ingest",
        module="src.ingestion.documents.image_text_reader",
        inputs=("evidence/source_files",),
        outputs=("outputs/source_documents",),
    ),
    # E-mail: every Outlook mailbox (PST) in the evidence folder, with its
    # attachments' text, then who wrote to whom and when, from the headers.
    Stage(
        name="mailboxes",
        group="emails",
        module="src.ingestion.emails.pst_collection",
        inputs=("evidence",),
        outputs=("outputs/source_documents",),
    ),
    Stage(
        name="email_network",
        group="emails",
        module="src.analysis.relationships.email_network",
        inputs=("outputs/source_documents",),
        outputs=("outputs/email_network",),
    ),
    # Entities: extraction, validation and clean-up.
    Stage(
        name="entity_analysis",
        group="entities",
        module="src.analysis.entities.batch_entity_analysis",
        inputs=("outputs/source_documents",),
        outputs=("outputs/validated_entities",),
    ),
    Stage(
        name="entity_store",
        group="entities",
        module="src.analysis.entities.entity_store",
        inputs=("outputs/validated_entities",),
        outputs=("outputs/entity_store.json",),
    ),
    Stage(
        name="entity_normalizer",
        group="entities",
        module="src.analysis.entities.entity_normalizer",
        inputs=("outputs/entity_store.json",),
        outputs=("outputs/entity_store_normalized.json",),
    ),
    Stage(
        name="entity_disambiguator",
        group="entities",
        module="src.analysis.entities.entity_disambiguator",
        inputs=("outputs/entity_store_normalized.json",),
        outputs=(DISAMBIGUATED_STORE,),
    ),
    Stage(
        name="relationship_filter",
        group="entities",
        module="src.analysis.entities.entity_relationship_filter",
        inputs=(DISAMBIGUATED_STORE,),
        outputs=("outputs/entity_store_relationship_ready.json",),
    ),
    # Relationships.
    Stage(
        name="relationships",
        group="relationships",
        module="src.analysis.relationships.relationship_builder",
        inputs=("outputs/entity_store_relationship_ready.json",),
        outputs=("outputs/relationship_store.json",),
    ),
    Stage(
        name="person_aliases",
        group="relationships",
        module="src.analysis.entities.person_alias_resolver",
        inputs=("outputs/relationship_store.json",),
        outputs=("outputs/person_alias_candidates.json",),
    ),
    # Timeline.
    Stage(
        name="temporal_normalizer",
        group="timeline",
        module="src.analysis.temporal.temporal_normalizer",
        inputs=(DISAMBIGUATED_STORE,),
        outputs=("outputs/temporal_store.json",),
    ),
    Stage(
        name="timeline_builder",
        group="timeline",
        module="src.analysis.temporal.timeline_builder",
        inputs=(
            DISAMBIGUATED_STORE,
            "outputs/temporal_store.json",
        ),
        outputs=("outputs/timeline_store.json",),
    ),
    # Search index used by hybrid search and RAG.
    Stage(
        name="semantic_index",
        group="search",
        module="src.search.semantic_search",
        arguments=("--build",),
        inputs=("outputs/source_documents",),
        outputs=("outputs/search/source_semantic",),
    ),
    # Review reports for a person to read.
    Stage(
        name="entity_quality_audit",
        group="audits",
        module="src.analysis.entities.entity_quality_audit",
        inputs=(DISAMBIGUATED_STORE,),
        outputs=("outputs/entity_quality_audit.json",),
    ),
    Stage(
        name="entity_conflict_review",
        group="audits",
        module="src.analysis.entities.entity_conflict_review",
        inputs=(DISAMBIGUATED_STORE,),
        outputs=("outputs/entity_conflict_review.json",),
    ),
    Stage(
        name="legal_entity_audit",
        group="audits",
        module="src.analysis.entities.legal_entity_audit",
        inputs=(DISAMBIGUATED_STORE,),
        outputs=("outputs/legal_entity_audit.json",),
    ),
    # Also reads outputs/source_images when the photo stages have run.
    Stage(
        name="duplicate_audit",
        group="audits",
        module="src.analysis.duplicate_audit",
        inputs=("outputs/source_documents",),
        outputs=("outputs/duplicate_audit.json",),
    ),
    # Photos: only with --with-photos or --only photos. Descriptions need
    # the vision model server running and take about a minute per photo.
    Stage(
        name="photo_metadata",
        group="photos",
        module="src.ingestion.images.photo_reader",
        arguments=("--source-root", PHOTO_SOURCE_ROOT),
        inputs=(PHOTO_SOURCE_ROOT,),
        outputs=("outputs/source_images",),
    ),
    # Reads only file headers; takes seconds.
    Stage(
        name="resave_check",
        group="photos",
        module="src.ingestion.images.resave_check",
        inputs=("outputs/source_images",),
        outputs=("outputs/source_images",),
    ),
    # SIFT keypoint matching on the CPU; about a second per photo or less.
    Stage(
        name="copy_move",
        group="photos",
        module="src.ingestion.images.copy_move",
        inputs=("outputs/source_images",),
        outputs=("outputs/source_images",),
    ),
    # No splice stage: no detector tested here separates splicing from
    # compression on camera photos (Decision 44).
    Stage(
        name="photo_descriptions",
        group="photos",
        module="src.ingestion.images.photo_describer",
        inputs=("outputs/source_images",),
        outputs=("outputs/source_images",),
    ),
    # Needs the YuNet and SFace model files; see face_analyzer.py.
    Stage(
        name="faces",
        group="photos",
        module="src.ingestion.images.face_analyzer",
        inputs=("outputs/source_images",),
        outputs=("outputs/faces",),
    ),
    # Needs the YOLOX model file; see object_detector.py.
    Stage(
        name="objects",
        group="photos",
        module="src.ingestion.images.object_detector",
        inputs=("outputs/source_images",),
        outputs=("outputs/source_images",),
    ),
    Stage(
        name="photo_index",
        group="photos",
        module="src.search.photo_search",
        arguments=("--build",),
        inputs=("outputs/source_images",),
        outputs=("outputs/search/photo_semantic",),
    ),
)

OPTIONAL_GROUPS = {
    "photos",
}


def resolve_names(
    names: list[str],
    stages: tuple[Stage, ...] = STAGES,
) -> set[str]:
    """Turn stage and group names into a set of stage names."""

    group_names = {
        stage.group
        for stage in stages
    }

    stage_names = {
        stage.name
        for stage in stages
    }

    selected = set()

    for name in names:
        if name in group_names:
            selected.update(
                stage.name
                for stage in stages
                if stage.group == name
            )

        elif name in stage_names:
            selected.add(
                name
            )

        else:
            raise ValueError(
                f"Unknown stage or group '{name}'. "
                f"Groups: {', '.join(sorted(group_names))}. "
                f"Stages: {', '.join(stage.name for stage in stages)}."
            )

    return selected


def select_stages(
    start_from: str | None = None,
    only: list[str] | None = None,
    include_photos: bool = False,
    stages: tuple[Stage, ...] = STAGES,
) -> list[Stage]:
    """Choose which stages to run, always in pipeline order."""

    if only:
        wanted = resolve_names(
            only,
            stages,
        )

        return [
            stage
            for stage in stages
            if stage.name in wanted
        ]

    selected = [
        stage
        for stage in stages
        if (
            include_photos
            or stage.group not in OPTIONAL_GROUPS
        )
    ]

    if start_from is None:
        return selected

    starting_names = resolve_names(
        [start_from],
        stages,
    )

    first_index = next(
        index
        for index, stage in enumerate(selected)
        if stage.name in starting_names
    )

    return selected[first_index:]


def build_command(
    stage: Stage,
) -> list[str]:
    """Build the command that runs one stage with this Python."""

    return [
        sys.executable,
        "-m",
        stage.module,
        *stage.arguments,
    ]


def get_git_commit(
    project_root: Path = PROJECT_ROOT,
) -> str | None:
    """Return the current git commit, or None outside a repository."""

    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        )

    except (OSError, subprocess.CalledProcessError):
        return None

    return completed.stdout.strip() or None


def has_uncommitted_changes(
    project_root: Path = PROJECT_ROOT,
) -> bool | None:
    """Return whether tracked or new files differ from the last commit.

    If they do, the logged commit does not fully describe the code that
    ran. Ignored folders such as evidence and outputs do not count.
    """

    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
        )

    except (OSError, subprocess.CalledProcessError):
        return None

    return bool(
        completed.stdout.strip()
    )


def build_environment(
    allow_online: bool,
) -> dict[str, str] | None:
    """Return the stage environment, forcing offline mode by default."""

    if allow_online:
        return None

    return {
        **os.environ,
        **OFFLINE_ENVIRONMENT,
    }


def run_stages(
    stages: list[Stage],
    log_directory: Path = RUN_LOG_DIRECTORY,
    dry_run: bool = False,
    allow_online: bool = False,
) -> dict[str, object]:
    """Run stages in order, stop at the first failure, and log the run."""

    started_at = datetime.now(
        timezone.utc
    )

    log = {
        "started_at": started_at.isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "uncommitted_changes": has_uncommitted_changes(),
        "offline": not allow_online,
        "python": sys.executable,
        "status": "dry_run" if dry_run else "success",
        "stages": [],
    }

    environment = build_environment(
        allow_online
    )

    failed = False

    for index, stage in enumerate(
        stages,
        start=1,
    ):
        command = build_command(
            stage
        )

        if dry_run or failed:
            log["stages"].append(
                {
                    "stage": stage.name,
                    "status": "dry_run" if dry_run else "not_run",
                    "command": command,
                }
            )

            if dry_run:
                print(
                    f"[{index}/{len(stages)}] {stage.name}: "
                    f"{' '.join(command[1:])}"
                )

            continue

        print()
        print("#" * 80)
        print(
            f"# [{index}/{len(stages)}] {stage.name} ({stage.group})"
        )
        print("#" * 80)

        stage_started = time.perf_counter()

        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
        )

        seconds = round(
            time.perf_counter() - stage_started,
            1,
        )

        status = (
            "success"
            if completed.returncode == 0
            else "failed"
        )

        log["stages"].append(
            {
                "stage": stage.name,
                "status": status,
                "command": command,
                "exit_code": completed.returncode,
                "seconds": seconds,
            }
        )

        if status == "failed":
            failed = True
            log["status"] = "failed"

    if dry_run:
        return log

    finished_at = datetime.now(
        timezone.utc
    )

    log["finished_at"] = finished_at.isoformat(
        timespec="seconds"
    )

    log_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = (
        log_directory
        / f"run-{started_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    )

    log_path.write_text(
        json.dumps(
            log,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    log["log_path"] = str(
        log_path
    )

    return log


def print_run_summary(
    log: dict[str, object],
) -> None:
    """Print one line per stage and the overall result."""

    print()
    print("=" * 80)
    print("PIPELINE RUN SUMMARY")
    print("=" * 80)

    for result in log["stages"]:
        seconds = result.get("seconds")
        timing = f"{seconds} s" if seconds is not None else ""

        print(
            f"  {result['stage']:<24} {result['status']:<10} {timing}"
        )

    print()
    print(f"Status: {log['status']}")
    print(f"Commit: {log['git_commit']}")

    if log["uncommitted_changes"]:
        print(
            "Warning: code had uncommitted changes, so this commit "
            "does not fully describe the code that ran."
        )

    if "log_path" in log:
        print(f"Log:    {log['log_path']}")


def main() -> None:
    """Run the pipeline from the command line."""

    parser = argparse.ArgumentParser(
        description="Run the forensic pipeline stages in order.",
    )

    parser.add_argument(
        "--from",
        dest="start_from",
        default=None,
        help="Start at this stage or group, e.g. entities.",
    )

    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated stages or groups to run.",
    )

    parser.add_argument(
        "--with-photos",
        action="store_true",
        help="Also run the photo stages (needs the vision server).",
    )

    parser.add_argument(
        "--allow-online",
        action="store_true",
        help=(
            "Let model libraries contact Hugging Face, "
            "e.g. to download a model the first time."
        ),
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List stages and groups, then exit.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would run without running it.",
    )

    arguments = parser.parse_args()

    if arguments.list:
        for stage in STAGES:
            optional = (
                "  (optional)"
                if stage.group in OPTIONAL_GROUPS
                else ""
            )

            print(
                f"{stage.group:<14} {stage.name}{optional}"
            )

        return

    try:
        stages = select_stages(
            start_from=arguments.start_from,
            only=(
                [
                    name.strip()
                    for name in arguments.only.split(",")
                    if name.strip()
                ]
                if arguments.only
                else None
            ),
            include_photos=arguments.with_photos,
        )

    except ValueError as error:
        parser.error(
            str(error)
        )

    log = run_stages(
        stages,
        dry_run=arguments.dry_run,
        allow_online=arguments.allow_online,
    )

    print_run_summary(
        log
    )

    if log["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
