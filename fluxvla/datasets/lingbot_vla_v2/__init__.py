"""FluxVLA-owned LingBot-VLA-v2 data pipeline.

The online path is a config-level composition of the shared ``ParquetDataset``
reader and the LingBot transforms, not a dedicated dataset class.
"""

from __future__ import annotations
import json
from pathlib import Path

__all__ = ['parquet_reader_type']


def parquet_reader_type(data_path: str) -> str:
    """Return the registered Parquet reader for a LeRobot dataset root.

    LingBot online training must not add a dedicated dataset class, so configs
    and the MCore builder resolve the shared v2/v3 reader through this helper
    instead of hard-coding one storage layout. Empty or not-yet-mounted dataset
    roots keep the v2 default so config loading and dry-run inspection never
    require a dataset checkout; the reader validates the metadata when the
    dataset is actually built.

    Args:
        data_path: LeRobot dataset root containing ``meta/info.json``.

    Returns:
        str: ``'ParquetDataset'`` for LeRobot v2 or
        ``'ParquetDatasetV3'`` for LeRobot v3.

    Raises:
        ValueError: The dataset declares an unsupported codebase version.
    """
    path = str(data_path or '').strip()
    if not path:
        return 'ParquetDataset'
    info_path = Path(path).expanduser() / 'meta' / 'info.json'
    if not info_path.is_file():
        return 'ParquetDataset'
    info = json.loads(info_path.read_text(encoding='utf-8'))
    version = str(info.get('codebase_version', ''))
    if version.startswith('v2.'):
        return 'ParquetDataset'
    if version.startswith('v3.'):
        return 'ParquetDatasetV3'
    raise ValueError(f'Unsupported LeRobot codebase_version: {version!r}')
