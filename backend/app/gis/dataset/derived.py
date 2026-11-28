"""Build the description of an output file before it is registered."""

from pathlib import Path
from typing import Any

from app.core.models import Dataset, DatasetKind, new_id


def derived_dataset(
    sources: tuple[Dataset, ...],
    output_path: str | Path,
    kind: DatasetKind,
    run_id: str | None,
    operation: str,
    tool_call_id: str | None,
    **parameters: Any,
) -> Dataset:
    target = Path(output_path).expanduser().resolve()
    return Dataset(
        id=new_id("ds"),
        name=target.stem,
        kind=kind,
        path=str(target),
        format=target.suffix.lower().lstrip("."),
        source_dataset_ids=[source.id for source in sources],
        created_by_run_id=run_id,
        metadata={"operation": operation, "parameters": parameters, "tool_call_id": tool_call_id},
    )
