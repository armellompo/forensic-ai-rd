import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import run_pipeline
from src.run_pipeline import (
    STAGES,
    build_command,
    run_stages,
    select_stages,
)


EXTERNAL_INPUTS = {
    "evidence/source_files",
    "evidence/Photo data",
}


def stage_names(
    stages,
):
    return [
        stage.name
        for stage in stages
    ]


def completed(
    command,
    return_code=0,
):
    return subprocess.CompletedProcess(
        command,
        return_code,
    )


class TestPipelineDefinition(
    unittest.TestCase
):

    def test_every_input_is_produced_by_an_earlier_stage(
        self,
    ):
        produced = set(
            EXTERNAL_INPUTS
        )

        for stage in STAGES:
            for input_path in stage.inputs:
                self.assertIn(
                    input_path,
                    produced,
                    f"{stage.name} reads {input_path} "
                    "before any stage writes it",
                )

            produced.update(
                stage.outputs
            )

    def test_stage_names_are_unique(
        self,
    ):
        names = stage_names(
            STAGES
        )

        self.assertEqual(
            len(names),
            len(set(names)),
        )

    def test_every_stage_module_exists(
        self,
    ):
        project_root = Path(
            run_pipeline.__file__
        ).resolve().parents[1]

        for stage in STAGES:
            module_path = (
                project_root
                / Path(*stage.module.split("."))
            ).with_suffix(".py")

            self.assertTrue(
                module_path.is_file(),
                f"{stage.name}: {module_path} not found",
            )

    def test_duplicate_audit_runs_with_the_audits(
        self,
    ):
        self.assertIn(
            "duplicate_audit",
            stage_names(
                select_stages(
                    only=["audits"],
                )
            ),
        )

    def test_command_runs_module_with_current_python(
        self,
    ):
        stage = next(
            stage
            for stage in STAGES
            if stage.name == "semantic_index"
        )

        self.assertEqual(
            build_command(stage),
            [
                sys.executable,
                "-m",
                "src.search.semantic_search",
                "--build",
            ],
        )


class TestStageSelection(
    unittest.TestCase
):

    def test_default_runs_everything_except_photos(
        self,
    ):
        selected = select_stages()

        self.assertTrue(
            selected
        )
        self.assertNotIn(
            "photos",
            {stage.group for stage in selected},
        )
        self.assertEqual(
            selected[0].name,
            "corpus_inventory",
        )

    def test_with_photos_adds_photo_stages_at_the_end(
        self,
    ):
        selected = select_stages(
            include_photos=True,
        )

        self.assertEqual(
            stage_names(selected)[-8:],
            ["photo_metadata", "resave_check", "copy_move", "splice", "photo_descriptions", "faces", "objects", "photo_index"],
        )

    def test_start_from_group_skips_earlier_stages(
        self,
    ):
        selected = select_stages(
            start_from="entities",
        )

        names = stage_names(
            selected
        )

        self.assertEqual(
            names[0],
            "entity_analysis",
        )
        self.assertNotIn(
            "corpus_ingest",
            names,
        )
        self.assertIn(
            "semantic_index",
            names,
        )

    def test_start_from_stage_name(
        self,
    ):
        selected = select_stages(
            start_from="relationships",
        )

        self.assertEqual(
            stage_names(selected)[0],
            "relationships",
        )

    def test_only_runs_named_stages_and_groups_in_pipeline_order(
        self,
    ):
        selected = select_stages(
            only=["semantic_index", "timeline"],
        )

        self.assertEqual(
            stage_names(selected),
            ["temporal_normalizer", "timeline_builder", "semantic_index"],
        )

    def test_only_can_select_photos(
        self,
    ):
        selected = select_stages(
            only=["photos"],
        )

        self.assertEqual(
            stage_names(selected),
            ["photo_metadata", "resave_check", "copy_move", "splice", "photo_descriptions", "faces", "objects", "photo_index"],
        )

    def test_unknown_name_lists_valid_names(
        self,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "entities",
        ):
            select_stages(
                start_from="entites",
            )


class TestRunStages(
    unittest.TestCase
):

    def setUp(
        self,
    ):
        self.temporary_directory = (
            tempfile.TemporaryDirectory()
        )

        self.log_directory = Path(
            self.temporary_directory.name
        ) / "pipeline_runs"

        for name, value in (
            ("get_git_commit", "abc1234"),
            ("has_uncommitted_changes", False),
        ):
            patcher = mock.patch.object(
                run_pipeline,
                name,
                return_value=value,
            )
            patcher.start()
            self.addCleanup(
                patcher.stop
            )

    def tearDown(
        self,
    ):
        self.temporary_directory.cleanup()

    def run_with(
        self,
        stages,
        side_effect,
    ):
        with mock.patch.object(
            run_pipeline.subprocess,
            "run",
            side_effect=side_effect,
        ) as run:
            log = run_stages(
                stages,
                log_directory=self.log_directory,
            )

        return log, run

    def test_stages_run_in_order_from_project_root(
        self,
    ):
        stages = select_stages(
            only=["timeline"],
        )

        log, run = self.run_with(
            stages,
            lambda command, **options: completed(command),
        )

        self.assertEqual(
            [
                call.args[0][2]
                for call in run.call_args_list
            ],
            [
                "src.analysis.temporal.temporal_normalizer",
                "src.analysis.temporal.timeline_builder",
            ],
        )
        self.assertEqual(
            run.call_args_list[0].kwargs["cwd"],
            run_pipeline.PROJECT_ROOT,
        )
        self.assertEqual(
            log["status"],
            "success",
        )

    def test_failure_stops_the_run_and_marks_the_rest_not_run(
        self,
    ):
        stages = select_stages(
            only=["relationships", "person_aliases", "timeline"],
        )

        def fail_on_aliases(
            command,
            **options,
        ):
            if command[2].endswith(
                "person_alias_resolver"
            ):
                return completed(
                    command,
                    return_code=1,
                )

            return completed(
                command
            )

        log, run = self.run_with(
            stages,
            fail_on_aliases,
        )

        self.assertEqual(
            run.call_count,
            2,
        )
        self.assertEqual(
            log["status"],
            "failed",
        )
        self.assertEqual(
            [
                (result["stage"], result["status"])
                for result in log["stages"]
            ],
            [
                ("relationships", "success"),
                ("person_aliases", "failed"),
                ("temporal_normalizer", "not_run"),
                ("timeline_builder", "not_run"),
            ],
        )

    def test_run_log_is_saved_with_code_version(
        self,
    ):
        log, run = self.run_with(
            select_stages(
                only=["semantic_index"],
            ),
            lambda command, **options: completed(command),
        )

        log_files = list(
            self.log_directory.glob("*.json")
        )

        self.assertEqual(
            len(log_files),
            1,
        )

        saved = json.loads(
            log_files[0].read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            saved["git_commit"],
            "abc1234",
        )
        self.assertEqual(
            saved["stages"][0]["exit_code"],
            0,
        )

    def test_stages_run_offline_by_default(
        self,
    ):
        log, run = self.run_with(
            select_stages(
                only=["semantic_index"],
            ),
            lambda command, **options: completed(command),
        )

        environment = run.call_args_list[0].kwargs["env"]

        self.assertEqual(
            environment["HF_HUB_OFFLINE"],
            "1",
        )
        self.assertEqual(
            environment["TRANSFORMERS_OFFLINE"],
            "1",
        )
        self.assertTrue(
            log["offline"]
        )

    def test_allow_online_does_not_force_offline(
        self,
    ):
        with mock.patch.object(
            run_pipeline.subprocess,
            "run",
            side_effect=lambda command, **options: completed(command),
        ) as run:
            log = run_stages(
                select_stages(
                    only=["semantic_index"],
                ),
                log_directory=self.log_directory,
                allow_online=True,
            )

        self.assertIsNone(
            run.call_args_list[0].kwargs["env"]
        )
        self.assertFalse(
            log["offline"]
        )

    def test_log_records_uncommitted_changes(
        self,
    ):
        with mock.patch.object(
            run_pipeline,
            "has_uncommitted_changes",
            return_value=True,
        ):
            log, run = self.run_with(
                select_stages(
                    only=["semantic_index"],
                ),
                lambda command, **options: completed(command),
            )

        self.assertTrue(
            log["uncommitted_changes"]
        )

    def test_dry_run_runs_nothing_and_saves_no_log(
        self,
    ):
        with mock.patch.object(
            run_pipeline.subprocess,
            "run",
        ) as run:
            log = run_stages(
                select_stages(),
                log_directory=self.log_directory,
                dry_run=True,
            )

        run.assert_not_called()
        self.assertEqual(
            log["status"],
            "dry_run",
        )
        self.assertFalse(
            self.log_directory.exists()
        )


if __name__ == "__main__":
    unittest.main()
