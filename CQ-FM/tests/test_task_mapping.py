import json
from pathlib import Path

from cqfm_research_imports import load_research_module


task_mapping = load_research_module("task_mapping")


def test_task_id_is_resolved_through_dataset_language_record(tmp_path: Path) -> None:
    env_config = tmp_path / "metaworld.json"
    manifest = tmp_path / "manifest.json"
    env_config.write_text(
        json.dumps(
            {
                "TASK_DESCRIPTIONS": {"reach-v3": "Reach a goal position"},
                # This alphabetical ID is deliberately different and must not
                # be used by Stage 3.
                "TASK_NAME_TO_ID": {"reach-v3": 40},
            }
        ),
        encoding="utf-8",
    )
    manifest.write_text(
        json.dumps({"task_records": [{"task": "Reach a goal position", "task_index": 42}]}),
        encoding="utf-8",
    )

    assert task_mapping.resolve_mt50_task_id("reach-v3", env_config, manifest) == 42
