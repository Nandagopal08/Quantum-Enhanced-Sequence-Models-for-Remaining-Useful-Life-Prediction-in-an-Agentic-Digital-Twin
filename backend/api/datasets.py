"""Dataset management and analysis (EDA, feature extraction)."""

from __future__ import annotations

import os

from fastapi import APIRouter, File, HTTPException, UploadFile

from .. import jobs
from ..datasets import cmapss, ims
from ..services import fleet
from ..storage import (DATASETS, download_dataset, extract_dataset, load_metadata, paths, require_storage,
                       verify_dataset, verify_zip)
from ..storage.datasets import archive_path, dataset_specs, update_metadata
from ..storage.fileio import read_json, sha256_file, utc_now
from .common import saved_result

router = APIRouter(prefix="/api", tags=["datasets"])


@router.get("/datasets")
def list_datasets():
    require_storage()
    meta = load_metadata()
    parts = {"cmapss": cmapss.available_subsets, "ims_bearings": ims.available_tests}
    out = []
    for spec in dataset_specs():
        status = verify_dataset(spec["name"])
        # parts (FD001…, 1st_test…) exist only once a dataset is extracted; a fresh install lists [] instead of failing
        out.append({"spec": spec, "status": status, "metadata": meta.get(spec["name"], {}),
                    "parts": parts[spec["name"]]() if status["ready"] else []})
    return out


@router.post("/datasets/{name}/download")
def download(name: str, force: bool = False):
    if name not in DATASETS:
        raise HTTPException(404, f"unknown dataset {name}")
    require_storage()

    def work(progress):
        progress(0.05, "downloading (resumes automatically if interrupted)")
        download_dataset(name, force=force)
        progress(0.7, "extracting")
        extract_dataset(name, force=force)
        fleet.clear_caches()
        return verify_dataset(name)

    return jobs.submit("dataset_download", {"dataset": name, "force": force}, work, heavy=False)


MAX_UPLOAD_BYTES = int(os.environ.get("QADT_MAX_UPLOAD_BYTES", 2 << 30))   # 2 GiB; the IMS archive is 1.07 GB


@router.post("/datasets/{name}/upload")
async def upload(name: str, file: UploadFile = File(...), allow_unofficial: bool = False):
    """Upload the dataset ZIP from your computer instead of downloading it. The file must be a valid ZIP of at most
    QADT_MAX_UPLOAD_BYTES and, unless ``allow_unofficial``, byte-identical (SHA-256) to the official NASA archive.
    The previously stored archive is kept as ``<name>.previous.zip``."""
    if name not in DATASETS:
        raise HTTPException(404, f"unknown dataset {name}")
    require_storage()
    target = archive_path(name)
    part = target.with_name(target.name + ".upload")
    target.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with open(part, "wb") as fh:
        while chunk := await file.read(8 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                fh.close()
                part.unlink(missing_ok=True)
                raise HTTPException(413, f"upload larger than {MAX_UPLOAD_BYTES / 1e9:.1f} GB")
            fh.write(chunk)
    ok, reason = verify_zip(part, deep=True)
    if not ok:
        part.unlink(missing_ok=True)
        raise HTTPException(422, f"uploaded file failed ZIP verification: {reason}")
    digest = sha256_file(part)
    expected = DATASETS[name].sha256
    if expected and digest != expected and not allow_unofficial:
        part.unlink(missing_ok=True)
        raise HTTPException(422, "uploaded archive is not the official NASA file (SHA-256 mismatch); "
                                 "pass allow_unofficial=true to use it anyway")
    if target.exists():
        os.replace(target, target.with_name(target.stem + ".previous.zip"))
    os.replace(part, target)
    update_metadata(name, download_status="complete", download_date=utc_now(), file_size_bytes=target.stat().st_size,
                    sha256=digest, zip_verified=True, extraction_status="not_extracted",
                    upload_filename=(file.filename or "")[:200], official_archive=(digest == expected) if expected else None,
                    error=None)

    def work(progress):
        progress(0.1, "extracting uploaded archive")
        extract_dataset(name, force=True)
        fleet.clear_caches()
        return verify_dataset(name)

    return jobs.submit("dataset_extract", {"dataset": name, "uploaded": file.filename}, work, heavy=False)


@router.get("/analysis/cmapss/{subset}")
def cmapss_eda(subset: str, refresh: bool = False):
    require_storage()
    if not refresh:
        try:
            return saved_result("dataset_reports", f"cmapss_{subset}_eda")
        except FileNotFoundError:
            pass
    return cmapss.eda(subset)


@router.get("/analysis/cmapss/{subset}/pipeline")
def cmapss_pipeline(subset: str):
    """Preprocessing decisions (dropped sensors, features, unit split) — recomputed if not saved."""
    require_storage()
    info = read_json(paths.splits("cmapss") / subset / "pipeline.json")
    if info is None:
        cmapss.prepare(cmapss.CmapssConfig(subset=subset))
        info = read_json(paths.splits("cmapss") / subset / "pipeline.json")
    return {k: v for k, v in info.items() if k != "scaler"}


@router.get("/analysis/ims/{test}")
def ims_eda(test: str):
    require_storage()
    try:
        return saved_result("dataset_reports", f"ims_{test}_eda")
    except FileNotFoundError:
        pass
    cache = [p for p in paths.features("ims_bearings").glob(f"{test}_features.*")] if paths.features("ims_bearings").is_dir() else []
    if not cache:
        raise HTTPException(409, f"features for {test} not extracted yet; POST /api/analysis/ims/{test}/features")
    return ims.eda(test)


@router.post("/analysis/ims/{test}/features")
def ims_features(test: str, force: bool = False):
    if test not in ims.TESTS:
        raise HTTPException(404, f"unknown IMS test {test}")
    require_storage()

    def work(progress):
        df = ims.extract_features(test, force=force, progress=lambda f: progress(0.05 + 0.85 * f, "extracting"))
        progress(0.95, "computing EDA")
        rep = ims.eda(test)
        fleet.clear_caches()
        return {"rows": len(df), "snapshots": rep["snapshots"], "duration_hours": rep["duration_hours"]}

    return jobs.submit("ims_features", {"test": test, "force": force}, work)


@router.delete("/datasets/{name}/partial")
def delete_partial(name: str):
    """Remove a stalled partial download so the next download starts from scratch."""
    require_storage()
    part = archive_path(name).with_name(archive_path(name).name + ".part")
    removed = part.exists()
    part.unlink(missing_ok=True)
    part.with_name(part.name + ".json").unlink(missing_ok=True)
    return {"removed": removed}
