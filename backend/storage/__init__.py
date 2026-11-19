"""Local persistent storage for the whole project (see backend.config for the folder layout).

Used by every script in ``scripts/``::

    from backend.storage import setup_storage, prepare_datasets, save_storage_page
    paths = setup_storage()          # creates the folder tree under the project root
    prepare_datasets()               # downloads/extracts only what is missing
    save_storage_page()              # prints the storage report, writes reports/storage_status.html
"""

from .artifacts import (
    ExperimentLogger,
    list_models,
    load_config,
    load_dataframe,
    load_model,
    load_splits,
    save_cleaned,
    save_config,
    save_dataframe,
    save_features,
    save_figure,
    save_metrics,
    save_model,
    save_report,
    save_result,
    save_splits,
)
from .checkpoints import CheckpointManager
from .datasets import (
    DATASETS,
    DatasetDownloadError,
    DatasetIntegrityError,
    DatasetNotReadyError,
    download_dataset,
    extract_dataset,
    find_files,
    load_metadata,
    prepare_datasets,
    require_dataset,
    verify_dataset,
    verify_zip,
)
from .local import (
    STORAGE_HELP,
    StorageUnavailableError,
    ensure_project_structure,
    require_storage,
    setup_storage,
    storage_available,
    storage_guard,
)
from .paths import ProjectPaths, paths
from .status import save_storage_page, storage_report

__all__ = [
    "CheckpointManager", "DatasetDownloadError", "DatasetIntegrityError", "DatasetNotReadyError", "DATASETS",
    "download_dataset", "ensure_project_structure", "ExperimentLogger", "extract_dataset", "find_files",
    "list_models", "load_config", "load_dataframe", "load_metadata", "load_model", "load_splits", "paths",
    "prepare_datasets", "ProjectPaths", "require_dataset", "require_storage", "save_cleaned", "save_config",
    "save_dataframe", "save_features", "save_figure", "save_metrics", "save_model", "save_report", "save_result",
    "save_splits", "save_storage_page", "setup_storage", "STORAGE_HELP", "storage_available", "storage_guard",
    "storage_report", "StorageUnavailableError", "verify_dataset", "verify_zip",
]
