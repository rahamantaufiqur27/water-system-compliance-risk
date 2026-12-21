"""Public water system records from EPA's Enforcement and Compliance History Online (ECHO).

Service documentation: https://echo.epa.gov/tools/web-services

One field does most of the work here: ``SDWA3yrComplQtrsHistory``, a string
with one character per quarter, oldest first:

    _  no violation identified
    V  noncompliance
    S  significant noncompliance
    U  undetermined

The first twelve characters are official quarters. A thirteenth, when present,
covers the period after the last official quarter and is ignored.

ECHO throttles anonymous clients and reports throttling as a JSON ``Error``
object with HTTP 200, so that case is retried.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://echodata.epa.gov/echo/sdw_rest_services."

# ECHO column IDs (from the service's metadata endpoint) and the names used here.
COLUMNS = {
    1: ("PWSName", "pws_name"), 2: ("PWSId", "pwsid"), 4: ("StateCode", "state"),
    10: ("PWSTypeCode", "pws_type"), 12: ("PrimarySourceCode", "primary_source"),
    14: ("PopulationServedCount", "population"), 15: ("PWSActivityCode", "activity"),
    17: ("OwnerTypeCode", "owner_type"), 51: ("SDWA3yrComplQtrsHistory", "history"),
}
NAMES = [name for _, name in COLUMNS.values()]


def _get(endpoint: str, params: dict, retries: int = 8) -> requests.Response:
    last = None
    for attempt in range(retries):
        try:
            resp = requests.get(BASE + endpoint, params=params, timeout=300,
                                headers={"User-Agent": "pwsrisk/0.1 (research)"})
            resp.raise_for_status()
            if '"Error"' not in resp.text[:300]:
                return resp
            last = RuntimeError(resp.text[:200])
        except requests.RequestException as exc:
            last = exc
        time.sleep(6 * (attempt + 1))
    raise RuntimeError(f"ECHO {endpoint} failed: {last}")


def parse(csv_text: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(csv_text), dtype=str, keep_default_na=False)
    frame = frame.rename(columns={echo: ours for echo, ours in COLUMNS.values()})
    return frame.reindex(columns=NAMES)


def fetch_state(state: str) -> pd.DataFrame:
    """Every public water system ECHO lists for one state."""
    query = _get("get_systems", {"output": "JSON", "p_st": state.upper()}).json()
    qid = query["Results"]["QueryID"]
    download = _get("get_download", {"output": "CSV", "qid": qid,
                                     "qcolumns": ",".join(str(c) for c in COLUMNS)})
    return parse(download.text)


def load(states: list[str], cache_dir: str | Path = "data") -> pd.DataFrame:
    """Download (or read cached) records for several states, active systems only."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for state in states:
        path = cache / f"echo_sdwa_{state.upper()}.csv"
        if path.exists():
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        else:
            frame = fetch_state(state)
            frame.to_csv(path, index=False)
        frames.append(frame)
    systems = pd.concat(frames, ignore_index=True)
    return systems[systems["activity"] == "A"].drop_duplicates("pwsid").reset_index(drop=True)
