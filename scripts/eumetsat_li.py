"""
Sibila® Beacon - access to the Meteosat lightning flash products in the EUMETSAT Data Store.

Copyright (c) 2026 Alisios Corporation. Licensed under the Apache License, Version 2.0. See LICENSE-APACHE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Needs the package eumdac and a free EUMETSAT account: put its key and secret in EUMETSAT_KEY and EUMETSAT_SECRET, or save them once with
"eumdac set-credentials". The files are for your own use: EUMETSAT does not allow their redistribution. Products less than one hour old are
subject to other conditions; see the EUMETSAT Data Policy.
"""
import os, shutil, time
from pathlib import Path

COLLECTION = "EO:EUM:DAT:0691"


def store():
    import eumdac
    k, s = os.environ.get("EUMETSAT_KEY"), os.environ.get("EUMETSAT_SECRET")
    if not (k and s):
        f = Path.home() / ".eumdac" / "credentials"
        if not f.exists(): raise RuntimeError("no EUMETSAT account: set EUMETSAT_KEY and EUMETSAT_SECRET")
        k, s = f.read_text().strip().split(",")[:2]
    return eumdac.DataStore(eumdac.AccessToken((k.strip(), s.strip()))).get_collection(COLLECTION)


def fetch(product, folder):
    """downloads one product (a zip file) and returns its path"""
    p = Path(folder) / f"{product}.zip"
    for k in range(4):
        try:
            with product.open() as r, open(p, "wb") as f: shutil.copyfileobj(r, f)
            return p
        except Exception:
            if k == 3: raise
            time.sleep(10 * (k + 1))
