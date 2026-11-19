"""Latin-American sequential datasets: download, verification metadata and dataset-specific preprocessing.

Three publicly licensed datasets were verified (source, publisher, country, licence, format) on 2026-11-14:

* ``petrobras_3w`` — 3W Dataset 2.0.0, Petrobras (Brazil): real oil-well sensor time series (1 Hz) with expert labels
  of normal operation and 9 kinds of undesirable events. Data files CC BY 4.0 (code Apache-2.0).
  https://github.com/petrobras/3W  · Vargas et al. (2019), J. Petroleum Sci. Eng., doi:10.1016/j.petrol.2019.106223.
* ``ons_load`` — Curva de carga horária (hourly load curve), ONS – Operador Nacional do Sistema Elétrico (Brazil):
  hourly average load (MWmed) of the four interconnected subsystems N, NE, S, SE/CO. CC BY 4.0.
  https://dados.ons.org.br/dataset/curva-carga  (public S3 bucket ``ons-aws-prod-opendata``, sa-east-1).
* ``ons_hydro`` — Dados hidrológicos de reservatórios em base horária, ONS (Brazil): hourly reservoir level and
  inflow / outflow / turbined / spilled flow per hydro plant. CC BY 4.0.
  https://dados.ons.org.br/dataset/dados-hidrologicos-res-ho

Candidates from other countries (Chile CEN / Energía Abierta, Argentina CAMMESA, Mexico CENACE, Colombia XM/SiMEM,
Uruguay ADME) were searched but no hourly series with a verifiable open licence and anonymous download was found, so
all three datasets are Brazilian — a stated limitation.

None of the datasets has remaining-useful-life labels; no RUL is fabricated. Tasks: 3W → window classification
(normal vs undesirable event, incl. transients); ONS load → next-hour load forecasting; ONS hydro → 6-hour-ahead change of
the upstream reservoir level. All splits are chronological (3W: per event class by instance start time), all scalers are
fitted on the training period / training instances only, and windows never cross split boundaries.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..storage import paths
from ..storage.fileio import write_bytes, write_text

log = logging.getLogger("qadt.research.latam")
UA = {"User-Agent": "qadt-research/1.0 (local research script)"}
WINDOW = 24
PREP_VERSION = 3
DATASET_PREP_VERSION = {"ons_hydro": 4}   # per-dataset changes after v3 (part of run specs)
#         # bump when preprocessing changes (invalidates datasets/processed/latin_america/*)

DATASETS = {
    "petrobras_3w": {
        "title": "3W Dataset 2.0.0 (oil wells, undesirable events)", "country": "Brazil",
        "publisher": "Petrobras (Petróleo Brasileiro S.A.)", "license": "CC BY 4.0 (data files); Apache-2.0 (code)",
        "source": "https://github.com/petrobras/3W", "files": "https://github.com/petrobras/3W/tree/main/dataset",
        "citation": "Vargas, R.E.V. et al. (2019) A realistic and public dataset with rare undesirable real events in oil "
                    "wells. J. Petroleum Science and Engineering 181, 106223. doi:10.1016/j.petrol.2019.106223",
        "domain": "oil & gas production (industrial equipment monitoring)", "sampling": "1 s (resampled here to 1 min)",
        "task": "classification: normal vs undesirable event (steady or transient) at the end of a 24-minute window",
        "labels": "expert labels per observation (class 0 normal, 1–9 events, 101–109 transients); unlabelled rows dropped",
    },
    "ons_load": {
        "title": "ONS hourly load curve (Curva de carga horária)", "country": "Brazil",
        "publisher": "ONS – Operador Nacional do Sistema Elétrico", "license": "CC BY 4.0",
        "source": "https://dados.ons.org.br/dataset/curva-carga",
        "files": "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_<year>.parquet",
        "citation": "ONS, Dados Abertos – Curva de Carga Horária (accessed 2026-11-14)",
        "domain": "electric power system (load forecasting)", "sampling": "1 h",
        "task": "regression: next-hour load (MWmed) of one subsystem from the previous 24 h",
        "labels": "the measured load itself (no external labels)",
    },
    "ons_hydro": {
        "title": "ONS hourly reservoir hydrological data (Dados hidrológicos – base horária)", "country": "Brazil",
        "publisher": "ONS – Operador Nacional do Sistema Elétrico", "license": "CC BY 4.0",
        "source": "https://dados.ons.org.br/dataset/dados-hidrologicos-res-ho",
        "files": "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/dados_hidrologicos_ho/DADOS_HIDROLOGICOS_HO_<yyyy>_<mm>.parquet",
        "citation": "ONS, Dados Abertos – Dados Hidrológicos dos Reservatórios em base horária (accessed 2026-11-14)",
        "domain": "hydroelectric plant operation (process measurements)", "sampling": "1 h",
        "task": "regression: change of the upstream reservoir level over the next 6 h from the previous 24 h",
        "labels": "the measured level itself (no external labels)",
    },
}


def raw_dir(name: str) -> Path:
    p = paths.root / "datasets" / "raw" / "latin_america" / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def processed_dir() -> Path:
    p = paths.root / "datasets" / "processed" / "latin_america"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _get(url: str, retries: int = 4) -> bytes:
    import requests

    for k in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=120)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                raise FileNotFoundError(url)
        except FileNotFoundError:
            raise
        except Exception as exc:  # network hiccup → retry
            log.debug("retry %s: %s", url, exc)
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"download failed: {url}")


def _download_many(items: list[tuple[str, Path]], progress) -> int:
    """Download (url, path) pairs that are not on disk yet; never re-downloads an existing file."""
    todo = [(u, p) for u, p in items if not p.exists()]
    progress(f"downloading {len(todo)} file(s) ({len(items) - len(todo)} already present)")
    n = 0
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_get, u): (u, p) for u, p in todo}
        for f in cf.as_completed(futs):
            u, p = futs[f]
            try:
                write_bytes(p, f.result())
                n += 1
            except FileNotFoundError:
                log.warning("not found (skipped): %s", u)
    return n


# ---------------------------------------------------------------- downloads


def download_ons_load(years: list[int], progress) -> list[Path]:
    d = raw_dir("ons_load")
    items = [(f"https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_{y}.parquet",
              d / f"CURVA_CARGA_{y}.parquet") for y in years]
    _download_many(items, progress)
    return [p for _, p in items if p.exists()]


def download_ons_hydro(years: list[int], progress) -> list[Path]:
    d = raw_dir("ons_hydro")
    items = [(f"https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/dados_hidrologicos_ho/"
              f"DADOS_HIDROLOGICOS_HO_{y}_{m:02d}.parquet", d / f"DADOS_HIDROLOGICOS_HO_{y}_{m:02d}.parquet")
             for y in years for m in range(1, 13)]
    _download_many(items, progress)
    return [p for _, p in items if p.exists()]


def download_3w(classes: list[int], max_normal: int, progress) -> list[Path]:
    """Real-well (``WELL-*``) instances of the given classes; class 0 limited to ``max_normal`` instances spread evenly
    over time. The GitHub file listing is cached in ``listing.json``."""
    d = raw_dir("petrobras_3w")
    listing_path = d / "listing.json"
    if listing_path.exists():
        listing = json.loads(listing_path.read_text())
    else:
        listing = {}
        for c in range(10):
            js = json.loads(_get(f"https://api.github.com/repos/petrobras/3W/contents/dataset/{c}"))
            listing[str(c)] = [{"name": x["name"], "size": x["size"], "url": x["download_url"]} for x in js
                               if x["name"].startswith("WELL")]
        write_text(listing_path, json.dumps(listing, indent=1))
    items = []
    for c in classes:
        files = sorted(listing[str(c)], key=lambda x: x["name"].split("_")[1])
        if c == 0 and len(files) > max_normal:
            idx = np.linspace(0, len(files) - 1, max_normal).round().astype(int)
            files = [files[i] for i in sorted(set(idx))]
        items += [(x["url"], d / str(c) / x["name"]) for x in files]
    _download_many(items, progress)
    return [p for _, p in items if p.exists()]


# ---------------------------------------------------------------- windowing helpers


def _cyc(ts: pd.DatetimeIndex) -> np.ndarray:
    h = ts.hour.to_numpy() + ts.minute.to_numpy() / 60
    dow = ts.dayofweek.to_numpy()
    return np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                     np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], axis=1)


def _windows(F: np.ndarray, y: np.ndarray, ends: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    idx = ends[:, None] + np.arange(-window + 1, 1)[None, :]
    return F[idx], y[ends]


def _sample(n: int, k: int | None, rng) -> np.ndarray:
    if k is None or n <= k:
        return np.arange(n)
    return np.sort(rng.choice(n, k, replace=False))


# ---------------------------------------------------------------- ONS load


def prepare_ons_load(cfg: dict, progress) -> dict:
    files = download_ons_load(cfg["years"], progress)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["val"] = pd.to_numeric(df["val_cargaenergiahomwmed"], errors="coerce")
    wide = df.pivot_table(index="din_instante", columns="id_subsistema", values="val", aggfunc="mean").sort_index()
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="h")
    wide = wide.reindex(full)
    stats = {"rows_hours": int(len(wide)), "missing_before_fill": {c: float(wide[c].isna().mean()) for c in wide},
             "period": [str(full[0]), str(full[-1])], "download_bytes": int(sum(f.stat().st_size for f in files))}
    wide = wide.interpolate(limit=6, limit_direction="both")
    rng = np.random.default_rng(cfg.get("seed", 0))
    split = {"train": (None, cfg["train_end"]), "val": (cfg["train_end"], cfg["val_end"]), "test": (cfg["val_end"], None)}
    domains, h = {}, cfg.get("horizon", 1)
    for dom in cfg["domains"]:
        s = wide[dom]
        tr_mask = s.index < pd.Timestamp(cfg["train_end"])
        mu, sd = float(s[tr_mask].mean()), float(s[tr_mask].std())
        z = ((s - mu) / sd).to_numpy()
        F = np.concatenate([z[:, None], _cyc(s.index)], axis=1)
        y = np.roll(z, -h)                               # target = load h hours after the window's last step
        valid = ~np.isnan(F).any(axis=1) & ~np.isnan(y)
        out = {"scale": {"mean": mu, "std": sd, "unit": "MWmed"}}
        for part, (lo, hi) in split.items():
            t = s.index
            ok = valid.copy()
            if lo:
                ok &= t >= pd.Timestamp(lo)
            if hi:
                ok &= t < pd.Timestamp(hi) - pd.Timedelta(hours=h)
            ends = np.where(ok)[0]
            ends = ends[ends >= WINDOW - 1]
            ends = ends[[np.isfinite(F[e - WINDOW + 1:e + 1]).all() and (lo is None or t[e - WINDOW + 1] >= pd.Timestamp(lo))
                         for e in ends]]
            ends = ends[_sample(len(ends), cfg["n"][part], rng)]
            X, Y = _windows(F, y, ends, WINDOW)
            out[part] = {"X": X, "y": Y, "t": t[ends].astype(str).tolist()}
        domains[dom] = out
    names = {"N": "Norte", "NE": "Nordeste", "S": "Sul", "SE": "Sudeste/Centro-Oeste"}
    meta = {"features": ["load (z, per subsystem, training-period scale)", "hour sin", "hour cos", "weekday sin",
                         "weekday cos"], "target": f"load {h} h ahead (z → MWmed)", "domain_names": names,
            "task_type": "regression", "stats": stats, "series": {d: wide[d].iloc[-24 * 14:].round(1).tolist()
                                                                 for d in cfg["domains"]},
            "distribution": {d: np.histogram(wide[d].dropna(), bins=40) for d in cfg["domains"]}}
    meta["distribution"] = {d: [v[0].tolist(), v[1].tolist()] for d, v in meta["distribution"].items()}
    return {"domains": domains, "meta": meta}


# ---------------------------------------------------------------- ONS hydro


HYDRO_VARS = ["val_nivelmontante", "val_vazaoafluente", "val_vazaodefluente", "val_vazaoturbinada", "val_vazaovertida"]


def prepare_ons_hydro(cfg: dict, progress) -> dict:
    files = download_ons_hydro(cfg["years"], progress)
    df = pd.concat([pd.read_parquet(f, columns=["nom_reservatorio", "tip_reservatorio", "nom_subsistema",
                                                "din_instante"] + HYDRO_VARS) for f in files], ignore_index=True)
    df = df[df["tip_reservatorio"].str.contains("Usina", na=False)]
    full = pd.date_range(df["din_instante"].min(), df["din_instante"].max(), freq="h")
    # plant selection: complete hourly records, a level that actually moves, largest turbined flow
    cand = []
    for name, g in df.groupby("nom_reservatorio"):
        g = g.drop_duplicates("din_instante").set_index("din_instante").reindex(full)
        comp = float(g[HYDRO_VARS].notna().all(axis=1).mean())
        lvl = g["val_nivelmontante"]
        moving = float(lvl.diff(6).abs().gt(0.005).mean())
        cand.append({"plant": name, "subsystem": g["nom_subsistema"].dropna().iloc[0] if g["nom_subsistema"].notna().any() else "",
                     "completeness": comp, "level_moving_share": moving,
                     "mean_turbined": float(g["val_vazaoturbinada"].mean())})
    ok = [c for c in cand if c["completeness"] >= cfg["min_completeness"] and c["level_moving_share"] >= 0.3]
    ok = sorted(ok, key=lambda c: -c["mean_turbined"])
    chosen = []
    for c in ok:                                       # prefer plants from different subsystems
        if c["subsystem"] not in {x["subsystem"] for x in chosen}:
            chosen.append(c)
        if len(chosen) == cfg["n_plants"]:
            break
    for c in ok:
        if len(chosen) == cfg["n_plants"]:
            break
        if c not in chosen:
            chosen.append(c)
    rng = np.random.default_rng(cfg.get("seed", 0))
    h = cfg.get("horizon", 6)
    domains, series = {}, {}
    for c in chosen:
        g = df[df["nom_reservatorio"] == c["plant"]].drop_duplicates("din_instante").set_index("din_instante").reindex(full)
        g = g[HYDRO_VARS].copy()
        # quality control (documented): a level of 0 or > 1 m away from its 25-h rolling median is a recording
        # glitch (a large reservoir cannot move that much in an hour); negative outflow / turbined / spilled flow is
        # physically invalid → set missing. Inflow is kept as published: ONS derives it by water balance, so small
        # negative values are legitimate.
        lv = g["val_nivelmontante"]
        med = lv.rolling(25, center=True, min_periods=5).median()
        bad_lv = (lv <= 0) | ((lv - med).abs() > 1.0)
        nonneg = HYDRO_VARS[2:]                          # outflow, turbined, spilled
        bad_q = g[nonneg] < 0
        c["qc_level_values_removed"] = int(bad_lv.sum())
        c["qc_negative_flows_removed"] = int(bad_q.to_numpy().sum())
        g.loc[bad_lv, "val_nivelmontante"] = np.nan
        g[nonneg] = g[nonneg].mask(bad_q)
        g = g.interpolate(limit=6, limit_direction="both")
        lvl_raw = g["val_nivelmontante"].copy()
        # flows are heavy-tailed and can be ~0 for years (e.g. spill during a drought) → a plain z-score explodes
        # (|z| > 20,000 seen for Sobradinho spill in 2023); signed log1p before standardisation (v4)
        for v in HYDRO_VARS[1:]:
            g[v] = np.sign(g[v]) * np.log1p(np.abs(g[v]))
        tr = g.index < pd.Timestamp(cfg["train_end"])
        mu, sd = g[tr].mean(), g[tr].std().replace(0, 1)
        Z = ((g - mu) / sd).to_numpy()
        lvl = lvl_raw.to_numpy()
        dl = np.roll(lvl, -h) - lvl                      # level change over the next h hours (m)
        dsd = float(np.nanstd(dl[np.asarray(tr)][:-h]))
        F = np.concatenate([Z, _cyc(g.index)[:, :2]], axis=1)
        y = dl / dsd
        valid = ~np.isnan(F).any(axis=1) & ~np.isnan(y)
        out = {"scale": {"mean": 0.0, "std": dsd, "unit": "m"}}
        for part, (lo, hi) in {"train": (None, cfg["train_end"]), "val": (cfg["train_end"], cfg["val_end"]),
                               "test": (cfg["val_end"], None)}.items():
            t = g.index
            okm = valid.copy()
            if lo:
                okm &= t >= pd.Timestamp(lo)
            if hi:
                okm &= t < pd.Timestamp(hi) - pd.Timedelta(hours=h)
            else:
                okm &= np.arange(len(t)) < len(t) - h
            ends = np.where(okm)[0]
            ends = ends[ends >= WINDOW - 1]
            ends = ends[[np.isfinite(F[e - WINDOW + 1:e + 1]).all() and (lo is None or t[e - WINDOW + 1] >= pd.Timestamp(lo))
                         for e in ends]]
            ends = ends[_sample(len(ends), cfg["n"][part], rng)]
            X, Y = _windows(F, y, ends, WINDOW)
            out[part] = {"X": X, "y": Y, "t": t[ends].astype(str).tolist()}
        key = c["plant"].replace(" ", "_")
        domains[key] = out
        series[key] = g["val_nivelmontante"].iloc[-24 * 30:].round(3).tolist()
    meta = {"features": ["upstream level", "inflow (signed log)", "outflow (log)", "turbined flow (log)",
                         "spilled flow (log)", "hour sin", "hour cos"],
            "target": f"upstream level change over {h} h (z → m)", "task_type": "regression", "plants": chosen,
            "candidates_considered": len(cand), "candidates_passing": len(ok), "series": series,
            "stats": {"period": [str(full[0]), str(full[-1])], "rows_hours": int(len(full)),
                      "download_bytes": int(sum(f.stat().st_size for f in files))}}
    return {"domains": domains, "meta": meta}


# ---------------------------------------------------------------- Petrobras 3W


def prepare_3w(cfg: dict, progress) -> dict:
    files = download_3w(cfg["classes"], cfg["max_normal"], progress)
    insts = []
    for f in files:
        try:
            d = pd.read_parquet(f)
        except Exception as exc:  # pragma: no cover
            log.warning("unreadable %s: %s", f, exc)
            continue
        cls = int(f.parent.name)
        d = d[d["class"].notna()]
        if d.empty:
            continue
        num = d.drop(columns=["class", "state"], errors="ignore").astype(float)
        m = num.resample("60s").mean()
        lab = d["class"].astype(float).resample("60s").max()
        insts.append({"file": f.name, "event_class": cls, "start": d.index.min(), "values": m, "label": lab})
    # variables available (≥ 90 % non-missing) in at least `var_coverage` of the instances
    cols = list(insts[0]["values"].columns)
    cover = {c: np.mean([i["values"][c].notna().mean() >= 0.9 for i in insts]) for c in cols}
    var = [c for c in cols if cover[c] >= cfg["var_coverage"]]
    var = [c for c in var if np.nanmax([np.nanstd(i["values"][c].to_numpy()) for i in insts if i["values"][c].notna().any()]) > 0]
    keep = [i for i in insts if all(i["values"][c].notna().mean() >= 0.9 for c in var)]
    progress(f"3W: {len(insts)} labelled real instances read; variables kept {var}; {len(keep)} instances have them all")
    # chronological split per event class (by instance start time)
    split_of = {}
    for cls in sorted({i["event_class"] for i in keep}):
        ii = sorted([i for i in keep if i["event_class"] == cls], key=lambda i: i["start"])
        n = len(ii)
        n_tr = max(1, int(round(0.6 * n)))
        n_va = max(1, int(round(0.2 * n))) if n >= 3 else 0
        for k, inst in enumerate(ii):
            split_of[inst["file"]] = "train" if k < n_tr else ("val" if k < n_tr + n_va else "test")
    tr_vals = pd.concat([i["values"][var] for i in keep if split_of[i["file"]] == "train"])
    mu, sd = tr_vals.mean(), tr_vals.std().replace(0, 1)
    rng = np.random.default_rng(cfg.get("seed", 0))
    parts = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    for i in keep:
        v = ((i["values"][var].ffill().bfill() - mu) / sd).to_numpy()
        lab = i["label"].reindex(i["values"].index).to_numpy()
        ends = np.arange(WINDOW - 1, len(v))
        ends = ends[np.isfinite(lab[ends])]
        if len(ends) == 0:
            continue
        X, _ = _windows(v, lab, ends, WINDOW)
        y = (lab[ends] != 0).astype(float)
        P = parts[split_of[i["file"]]]
        P[0].append(X)
        P[1].append(y)
        P[2].extend([i["event_class"]] * len(y))
    out = {"scale": {"unit": "probability"}}
    stats = {}
    for part, (Xs, ys, cs) in parts.items():
        X, y, cl = np.concatenate(Xs), np.concatenate(ys), np.array(cs)
        k = cfg["n"][part]
        if part == "train" and k and len(y) > k:      # balanced training sample
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            kp = min(len(pos), k // 2)
            idx = np.sort(np.concatenate([rng.choice(pos, kp, replace=False), rng.choice(neg, k - kp, replace=False)]))
        else:
            idx = _sample(len(y), k, rng)
        out[part] = {"X": X[idx], "y": y[idx], "event_class": cl[idx].tolist()}
        stats[part] = {"windows_available": int(len(y)), "windows_used": int(len(idx)),
                       "positive_share_used": float(y[idx].mean()),
                       "instances": int(sum(1 for i in keep if split_of[i["file"]] == part))}
    per_class = {}
    for i in keep:
        per_class.setdefault(str(i["event_class"]), {"train": 0, "val": 0, "test": 0})[split_of[i["file"]]] += 1
    first = next(i for i in keep if i["event_class"] != 0)
    meta = {"features": var, "target": "1 if the observation at the window end is an undesirable event (steady or "
            "transient), else 0", "task_type": "classification", "instances_read": len(insts),
            "instances_used": len(keep), "instances_per_class_split": per_class, "split_stats": stats,
            "variable_coverage": cover, "files": len(files),
            "stats": {"download_bytes": int(sum(f.stat().st_size for f in files)),
                      "period": [str(min(i["start"] for i in keep)), str(max(i["start"] for i in keep))]},
            "example": {"file": first["file"], "variable": var[0],
                        "values": first["values"][var[0]].round(1).tolist()[:600],
                        "label": np.nan_to_num(first["label"].to_numpy(), nan=-1).tolist()[:600]}}
    return {"domains": {"3W": out}, "meta": meta}


def prep_version(name: str) -> int:
    return DATASET_PREP_VERSION.get(name, PREP_VERSION)


PREPARE = {"petrobras_3w": prepare_3w, "ons_load": prepare_ons_load, "ons_hydro": prepare_ons_hydro}


def prepare(name: str, cfg: dict, progress) -> dict:
    """Prepare (once) and cache ``datasets/processed/latin_america/<name>.npz`` + ``<name>_meta.json``."""
    npz, mj = processed_dir() / f"{name}.npz", processed_dir() / f"{name}_meta.json"
    if npz.exists() and mj.exists():
        meta = json.loads(mj.read_text())
        if meta.get("prep_config") == cfg and meta.get("prep_version") == prep_version(name):
            return meta
    res = PREPARE[name](cfg, progress)
    arrays = {}
    for dom, parts in res["domains"].items():
        for part in ("train", "val", "test"):
            arrays[f"{dom}|{part}|X"] = parts[part]["X"].astype(np.float64)
            arrays[f"{dom}|{part}|y"] = parts[part]["y"].astype(np.float64)
    import io

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    write_bytes(npz, buf.getvalue())
    meta = {**res["meta"], "name": name, **DATASETS[name], "prep_config": cfg, "prep_version": prep_version(name),
            "domains": {d: {"scale": p["scale"], **{f"n_{k}": int(len(p[k]["y"])) for k in ("train", "val", "test")},
                            "positive_share": {k: float(np.mean(p[k]["y"])) for k in ("train", "val", "test")}
                            if res["meta"]["task_type"] == "classification" else None,
                            "test_times": p["test"].get("t", [])[:2000]}
                        for d, p in res["domains"].items()},
            "n_features": int(next(iter(res["domains"].values()))["train"]["X"].shape[-1]), "window": WINDOW,
            "prepared": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write_text(mj, json.dumps(meta, indent=1, default=str))
    return meta


def load_arrays(name: str) -> dict:
    z = np.load(processed_dir() / f"{name}.npz")
    out: dict = {}
    for k in z.files:
        dom, part, a = k.split("|")
        out.setdefault(dom, {}).setdefault(part, {})[a] = z[k]
    return out


def load_meta(name: str) -> dict:
    return json.loads((processed_dir() / f"{name}_meta.json").read_text())
