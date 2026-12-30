"""
Sibila® Beacon - shared functions: hashing, time and access to the public data.

Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Imported by the other programs; not run directly. Data go to the folder "data", or to the one named in SIBILA_BEACON_DATA.
"""
from __future__ import annotations
import csv, gzip, hashlib, io, json, os, re, time, urllib.error, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

HEADER = "Sibila® Beacon - Alisios Corporation\nCopyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE."
REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SIBILA_BEACON_DATA", REPO / "data"))
USER_AGENT = "beacon-recomputation (code from github.com/alisioscorp/sibila-beacon)"
GLM_BUCKET = "noaa-goes19"
GLM_PREFIX = "GLM-L2-LCFA"
METAR_URL = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"
BTC_APIS = ["https://mempool.space/api", "https://blockstream.info/api"]
_GLM_START = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)_")


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%SZ} {msg}", flush=True)


def sha3(data: bytes) -> str:
    return hashlib.sha3_512(data).hexdigest()


def sha3_file(path: Path) -> str:
    h = hashlib.sha3_512()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url} ({last})")


def write_new(path: Path, data: bytes) -> None:
    """Write a file that must not already exist (outputs are never overwritten)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(path)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def btc_get_all(path: str, as_json: bool = True) -> dict:
    """Query every API; return {api: value}. One API down is tolerated; callers check agreement."""
    vals = {}
    for base in BTC_APIS:
        try:
            raw = http_get(f"{base}{path}", timeout=30)
            vals[base] = json.loads(raw) if as_json else raw.decode().strip()
        except Exception as e:
            log(f"warning: {base}{path}: {e}")
    if not vals:
        raise RuntimeError(f"no Bitcoin API answered {path}")
    return vals


def btc_tip_height() -> int:
    """Highest tip reported (APIs may differ by a block for a few seconds)."""
    return max(int(v) for v in btc_get_all("/blocks/tip/height", as_json=False).values())


def btc_block_hash(height: int) -> tuple[str, list[str]]:
    vals = {}
    for base in BTC_APIS:
        try:
            vals[base] = http_get(f"{base}/block-height/{height}", timeout=30).decode().strip()
        except Exception as e:
            log(f"warning: {base} block-height {height}: {e}")
    if not vals:
        raise RuntimeError(f"no Bitcoin API answered block-height {height}")
    if len(set(vals.values())) > 1:
        raise RuntimeError(f"Bitcoin APIs disagree on block {height}: {vals}")
    return next(iter(vals.values())), sorted(vals)


def glm_start_time(key: str) -> datetime | None:
    m = _GLM_START.search(key)
    if not m:
        return None
    y, doy, hh, mm, ss, tenth = (int(x) for x in m.groups())
    return datetime(y, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh, minutes=mm,
                                                               seconds=ss, milliseconds=100 * tenth)


def s3_list(bucket: str, prefix: str) -> list[str]:
    keys, token = [], None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}"
        if token:
            url += "&continuation-token=" + urllib.request.quote(token, safe="")
        root = ET.fromstring(http_get(url))
        keys += [e.text for e in root.findall("s3:Contents/s3:Key", ns)]
        nxt = root.find("s3:NextContinuationToken", ns)
        if nxt is None or not nxt.text:
            return keys
        token = nxt.text


def glm_keys_for_window(t0: datetime, t1: datetime) -> list[str]:
    """GLM files whose start time is in [t0, t1)."""
    keys, hour = [], t0.replace(minute=0, second=0, microsecond=0)
    while hour < t1:
        prefix = f"{GLM_PREFIX}/{hour:%Y}/{hour.timetuple().tm_yday:03d}/{hour:%H}/"
        for k in s3_list(GLM_BUCKET, prefix):
            st = glm_start_time(k)
            if st is not None and t0 <= st < t1:
                keys.append(k)
        hour += timedelta(hours=1)
    return sorted(keys)


def glm_download(key: str) -> bytes:
    return http_get(f"https://{GLM_BUCKET}.s3.amazonaws.com/{key}", timeout=120)


def metar_snapshot() -> bytes:
    return http_get(METAR_URL, timeout=120)


def metar_rows(gz_bytes: bytes) -> list[dict]:
    text = gzip.decompress(gz_bytes).decode("utf-8", errors="replace")
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith("raw_text,")), None)
    if start is None:
        raise ValueError("METAR cache: header line starting with 'raw_text,' not found; format changed?")
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
