from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import sqlite3


class DescriptionStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.connection = sqlite3.connect(
            self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60.0)

    def get_all(
        self,
        panoid: str,
        subimage_index: int,
    ) -> dict[int, str]:
        rows = self.connection.execute(
            """
            SELECT prompt_index, description
            FROM descriptions
            WHERE panoid = ?
              AND subimage_index = ?
            ORDER BY prompt_index
            """,
            (panoid, subimage_index),
        ).fetchall()

        return {
            prompt_index: description
            for prompt_index, description in rows
        }


    def get_many(
        self,
        crop_keys: Iterable[tuple[str, int]],
    ) -> dict[tuple[str, int], list[str]]:
        """Load the requested prompt descriptions for each panorama crop."""
        crop_keys = list(dict.fromkeys(crop_keys))
        prompt_indices = [0, 1, 2, 3]

        if not crop_keys:
            return {}

        panoids = list(dict.fromkeys(panoid for panoid, _ in crop_keys))
        pano_placeholders = ",".join("?" for _ in panoids)
        prompt_placeholders = ",".join("?" for _ in prompt_indices)

        rows = self.connection.execute(
            f"""
            SELECT panoid, subimage_index, prompt_index, description
            FROM descriptions
            WHERE panoid IN ({pano_placeholders})
              AND prompt_index IN ({prompt_placeholders})
            ORDER BY panoid, subimage_index, prompt_index
            """,
            [*panoids, *prompt_indices],
        ).fetchall()

        requested_keys = set(crop_keys)
        descriptions: dict[tuple[str, int], dict[int, str]] = {key: {} for key in crop_keys}

        for panoid, subimage_index, prompt_index, description in rows:
            key = (panoid, subimage_index)
            if key in requested_keys:
                descriptions[key][prompt_index] = description

        missing = [
            (panoid, subimage_index, prompt_index)
            for panoid, subimage_index in crop_keys
            for prompt_index in prompt_indices
            if prompt_index not in descriptions[(panoid, subimage_index)]
        ]
        if missing:
            preview = ", ".join(
                f"{panoid}[crop {subimage_index}, prompt {prompt_index + 1}]"
                for panoid, subimage_index, prompt_index in missing[:5]
            )
            raise KeyError(
                f"Missing {len(missing)} requested description(s) in {self.path}: {preview}"
            )

        return {
            key: [descriptions[key][prompt_index] for prompt_index in prompt_indices]
            for key in crop_keys
        }

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "DescriptionStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
