# Sibila® Beacon

A public randomness beacon built on observations of nature that anybody can download again, and the certificate that says how unpredictable those observations are, and to whom.

This repository holds the code of the paper *Min-entropy certificates for public randomness using geophysical observations* (Á. G. Muñoz): the program that makes the pulses, two independent programs that check them, and the analysis behind the certificate. The Sibila® Beacon is developed by [Alisios Corporation](https://alisioscorporation.com).

## Status

Version Open v1 is public at https://beacon.alisioscorporation.com, with a pulse every hour since the window of 08:00 UTC on 2 January 2027. Every pulse of the public series carries the label `SIBILA-BEACON-OPEN-V1`. A private trial ran before it from 29 December 2026, with the label `SIBILA-BEACON-OPEN-V1-SHADOW` and another key. Please do not use the pulses of the trial for draws. One of them is in `example/`, so that the checks can be tried without the site.

## Method

One hour before each window of 60 minutes, a signed notice fixes the rules, a Bitcoin block hash and one weather report (METAR) per country, and outside authorities time-stamp it. During the window two satellites observe lightning: GOES-19, whose files NOAA publishes, and Meteosat, whose files EUMETSAT publishes. The files that arrive before the deadline are hashed together with the notice. The result goes through 2^36 sequential SHA-256 steps, which take longer than the time left to change an input. The output has 512 bits, and the record is signed with SLH-DSA (FIPS 205).

Only the position of the lightning flashes is credited with entropy. In the quietest hour measured, one satellite gives at least 18,600 bits, against the 576 needed, for the attackers named in the paper. The values of the four seasons are in `certificate.json`. The limits of the claim are in the Discussion of the paper.

## Checking a pulse

Python 3.9 or later is enough. With OpenSSL the outside time stamps are checked too, and with a C compiler the whole slow computation can be repeated.

```
python3 scripts/beacon_check_open.py 20270102T0800Z
python3 scripts/beacon_check_open.py 20261230T1500Z --folder example
python3 scripts/beacon_check_open.py 20261230T1500Z --folder example --full
```

The first command checks a pulse of the public series and the second the example, and both repeat 4 of the 1,024 parts of the slow computation, chosen at random. The third repeats them all, which takes several minutes on all cores. The GOES-19 files are downloaded again from the public archives. The Meteosat files may not be redistributed, so the record has only their names and SHA3-512 hashes. With a free EUMETSAT account they can be listed and hashed again:

```
pip install eumdac
export EUMETSAT_KEY=...  EUMETSAT_SECRET=...
python3 scripts/beacon_open_li.py 2026-12-30T15:00:00Z 2026-12-30T16:00:00Z
```

A second checker shares no code with the program that makes the pulses:

```
cc -O3 -pthread scripts/beacon_recheck_hash.c -o scripts/beacon_recheck_hash
python3 scripts/beacon_recheck.py example 20261230T1500Z
```

## Contents

| File | Purpose |
|---|---|
| `recipe.json` | the rules of the public series, with its label and first value; their hash is in every notice |
| `certificate.json` | certified values in four seasons of 2026 |
| `example/` | one pulse of the trial with its notice, time stamps, inputs, checkpoints and public key |
| `scripts/beacon_open.py`, `beacon_open_li.py`, `beacon_slowhash.c` | make the notices and pulses |
| `scripts/beacon_check_open.py` | checks one pulse |
| `scripts/beacon_recheck.py`, `beacon_recheck_hash.c` | second checker, written separately |
| `scripts/beacon_pilot_fetch.py`, `beacon_season_fetch.py` | download the lightning data of the paper |
| `scripts/beacon_pilot_analysis.py`, `beacon_pilot_followup.py` | attackers, scores, controls and faulty cells (Section 4) |
| `scripts/beacon_certificate.py` | certificate by season (Section 4) |
| `scripts/beacon_order_check.py` | publication times of the inputs (Section 5) |
| `scripts/beacon_entropy_addition_check.py` | numerical check of the propositions (Appendix A) |
| `scripts/entropy_90b.py`, `entropy_90b_extra.py` | NIST SP 800-90B estimators (Appendix B) |
| `scripts/beacon_pilot_selftest.py` | tests of the scores on sources with known answers |
| `scripts/beacon_common.py`, `eumetsat_li.py` | shared functions and access to EUMETSAT |

Every program explains itself with `--help`.

## Repeating the analysis

```
pip install numpy netCDF4 eumdac
python3 scripts/beacon_pilot_selftest.py
python3 scripts/beacon_pilot_fetch.py
python3 scripts/beacon_season_fetch.py
python3 scripts/beacon_pilot_analysis.py
python3 scripts/beacon_pilot_followup.py
python3 scripts/beacon_certificate.py
```

Two parts are not included. The code of Appendix C and example real-time lightning forecasts of attacker A4 are available from the author on reasonable request. Without the forecasts that attacker is left out.

## Making pulses

This needs [liboqs](https://github.com/open-quantum-safe/liboqs) with its Python package, OpenSSL 3, eumdac with an EUMETSAT account, and the slow hash:

```
cc -O2 -w scripts/beacon_slowhash.c -o scripts/beacon_slowhash -lcrypto -lpthread
python3 scripts/beacon_open.py --preflight
```

The signing key is made at the first run, outside this folder, and must never be published. A beacon run by somebody else is not the Sibila® Beacon and needs its own label.

## Data

GOES-19 GLM Level 2 data are produced by NOAA. Meteosat Lightning Imager data are produced by EUMETSAT and subject to its [data policy](https://www.eumetsat.int/data-policy). Weather reports come from the Aviation Weather Center of NOAA, and Bitcoin block hashes from two public explorers. None of these institutions endorses this work.

## Citation

> Muñoz, Á. G. (2027). Min-entropy certificates for public randomness using geophysical observations. Preprint.

## Use of the random values

The random values that the Sibila® Beacon publishes may be used by anybody, companies included, free of charge. The conditions may change for later values, but not for those already published. The values come without warranty, and those of the trial should not be used for draws.

Alisios Corporation offers paid services on top: the design of a draw with its report, certificates for other observations or forecasts, and checks on whether an insurance trigger could have been foreseen.

## Licence

The repository has two licences. The header of each program names its own.

| Files | Licence | Commercial use |
|---|---|---|
| `example/`, `recipe.json`, `scripts/beacon_check_open.py`, `scripts/beacon_recheck.py`, `scripts/beacon_recheck_hash.c`, `scripts/beacon_open_li.py`, `scripts/eumetsat_li.py` | Apache License 2.0 (`LICENSE-APACHE`) | allowed |
| everything else | Alisios Open Non-Commercial License (AONCL) v1.0 (`LICENSE`) | needs prior written authorisation from Alisios Corporation |

Anybody can therefore verify a pulse, and build the verification into their own systems. Neither licence gives the right to use the names Sibila® or Alisios for other products.

## Contact

Ángel G. Muñoz, angel.g.munoz@alisioscorporation.com, Alisios Corporation, https://alisioscorporation.com
