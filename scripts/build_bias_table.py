#!/usr/bin/env python3
"""Build sat_biases.json for Ionoscope from CAS multi-GNSS DCB products.

Standard library only, so the GitHub Action needs no pip install.

What it does
1. Downloads the most recent N daily CAS DCB files (Bias-SINEX, open HTTPS, no login).
2. Parses satellite DSB entries for the signal pairs the phone uses
   (GPS and Galileo C1C-C5Q and C1C-C5X). OSB entries are differenced if DSB is absent.
3. Takes the median across days per satellite and pair, and records day-to-day spread.
4. Runs sanity checks and writes sat_biases.json. Exits non-zero (and writes nothing)
   if the checks fail, so a bad download never reaches the app.

Sign convention (the single place it is defined)
    dsb_ns        = DSB(OBS1 - OBS2) exactly as published (e.g. C1C - C5Q), in ns
    correction_ns = SIGN * dsb_ns = satellite contribution to the phone's (L5 - L1) code delay
    The app computes: corrected_delay_ns = raw_delay_ns - correction_ns - receiver_bias_ns
    SIGN defaults to -1 (observation = truth + bias, so L5 - L1 contains B5 - B1 = -DSB).
    verify_bias.py `sign` checks this against real data. If it says the sign is wrong,
    change BIAS_SIGN below (or the env var) and rerun the workflow. The app never changes.

Usage
    python build_bias_table.py --out sat_biases.json
    python build_bias_table.py --out sat_biases.json --local path/to/*.BSX[.gz]   (offline/testing)
"""
import argparse, datetime as dt, gzip, io, json, os, re, statistics, sys, urllib.error, urllib.request

BASE = os.environ.get('CAS_BIAS_BASE', 'https://data.bdsmart.cn/pub/product/bias')
N_DAYS = int(os.environ.get('BIAS_N_DAYS', '7'))
LOOKBACK_DAYS = int(os.environ.get('BIAS_LOOKBACK_DAYS', '30'))
BIAS_SIGN = int(os.environ.get('BIAS_SIGN', '-1'))
PAIRS = [('C1C', 'C5Q'), ('C1C', 'C5X')]
CONSTELLATIONS = {'G': 'GPS', 'E': 'GALILEO'}
MIN_SATS = {'G': 15, 'E': 15}     # per constellation, for the primary C1C-C5Q pair
MAX_ABS_NS = 50.0                 # any |DSB| above this is treated as corrupt
SCHEMA_VERSION = 1

TIME_RE = re.compile(r'^\d{2,4}:\d{3}:\d{5}$')
OBS_RE = re.compile(r'^[CL]\d[A-Z]$')
PRN_RE = re.compile(r'^[GERCJIS]\d{2}$')


def parse_bsx(text):
    """Return list of dicts for satellite (not station) DSB/OSB records in ns."""
    out = []
    in_block = False
    for line in text.splitlines():
        if line.startswith('+BIAS/SOLUTION'):
            in_block = True; continue
        if line.startswith('-BIAS/SOLUTION'):
            in_block = False; continue
        if not in_block or line.startswith('*') or not line.strip():
            continue
        tok = line.split()
        kind = tok[0]
        if kind not in ('DSB', 'OSB'):
            continue
        # locate PRN; satellite records have PRN followed directly by an observation code
        try:
            ip = next(i for i, t in enumerate(tok[1:4], 1) if PRN_RE.match(t))
        except StopIteration:
            continue
        rest = tok[ip + 1:]
        if not rest or not OBS_RE.match(rest[0]):
            continue                      # a station name sits here: receiver bias, skip
        if kind == 'DSB':
            if len(rest) < 2 or not OBS_RE.match(rest[1]):
                continue
            o1, o2, rest = rest[0], rest[1], rest[2:]
        else:
            o1, o2, rest = rest[0], None, rest[1:]
        if len(rest) < 4 or not (TIME_RE.match(rest[0]) and TIME_RE.match(rest[1])):
            continue
        unit = rest[2]
        try:
            val = float(rest[3]); std = float(rest[4]) if len(rest) > 4 else None
        except ValueError:
            continue
        if unit.lower() == 'ns':
            pass
        elif unit.lower() in ('s', 'sec'):
            val *= 1e9; std = std * 1e9 if std is not None else None
        else:
            continue                      # cycles or other units are not code biases
        out.append(dict(kind=kind, prn=tok[ip], o1=o1, o2=o2, ns=val, std=std))
    return out


def pair_values(records):
    """{(prn, 'C1C-C5Q'): (value_ns, std_ns)} using DSB, falling back to OSB differences."""
    res = {}
    osb = {}
    for r in records:
        if r['kind'] == 'OSB':
            osb[(r['prn'], r['o1'])] = r
    for r in records:
        if r['kind'] != 'DSB' or r['prn'][0] not in CONSTELLATIONS:
            continue
        for o1, o2 in PAIRS:
            if r['o1'] == o1 and r['o2'] == o2:
                res[(r['prn'], f'{o1}-{o2}')] = (r['ns'], r['std'])
            elif r['o1'] == o2 and r['o2'] == o1:          # published the other way round
                res.setdefault((r['prn'], f'{o1}-{o2}'), (-r['ns'], r['std']))
    for (prn, o1), r1 in osb.items():
        if prn[0] not in CONSTELLATIONS:
            continue
        for a, b in PAIRS:
            if o1 == a and (prn, b) in osb and (prn, f'{a}-{b}') not in res:
                r2 = osb[(prn, b)]
                s = None
                if r1['std'] is not None and r2['std'] is not None:
                    s = (r1['std'] ** 2 + r2['std'] ** 2) ** 0.5
                res[(prn, f'{a}-{b}')] = (r1['ns'] - r2['ns'], s)
    return res


def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={'User-Agent': 'ionoscope-bias-bot'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    if url.endswith('.gz') or data[:2] == b'\x1f\x8b':
        data = gzip.decompress(data)
    return data.decode('ascii', errors='replace')


def candidate_urls(day):
    y, doy = day.year, day.timetuple().tm_yday
    name = f'CAS0MGXRAP_{y}{doy:03d}0000_01D_01D_DCB.BSX'
    for sub in (f'{y}', f'{y}/{doy:03d}', 'daybias'):
        for ext in ('.gz', ''):
            yield f'{BASE}/{sub}/{name}{ext}', name


def download_recent(n_days, lookback):
    got = []
    today = dt.datetime.now(dt.timezone.utc).date()
    for k in range(1, lookback + 1):
        day = today - dt.timedelta(days=k)
        for url, name in candidate_urls(day):
            try:
                txt = fetch(url)
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
                continue
            if '+BIAS/SOLUTION' in txt:
                got.append((day.isoformat(), url, txt))
                print(f'  ok  {url}', file=sys.stderr)
                break
        if len(got) >= n_days:
            break
    return got


def build(day_files):
    per = {}
    for day, src, txt in day_files:
        for key, (v, s) in pair_values(parse_bsx(txt)).items():
            per.setdefault(key, []).append((day, v, s))
    sats = {}
    for (prn, pair), vals in sorted(per.items()):
        v = [x[1] for x in vals]
        med = statistics.median(v)
        spread = statistics.pstdev(v) if len(v) > 1 else None
        stds = [x[2] for x in vals if x[2] is not None]
        e = sats.setdefault(prn, dict(prn=prn, constellation=CONSTELLATIONS[prn[0]], svid=int(prn[1:]), pairs={}))
        e['pairs'][pair] = dict(
            dsb_ns=round(med, 4),
            correction_ns=round(BIAS_SIGN * med, 4),
            formal_std_ns=round(statistics.median(stds), 4) if stds else None,
            day_spread_ns=round(spread, 4) if spread is not None else None,
            n_days=len(v))
    return sats


def check(sats):
    problems = []
    for c, need in MIN_SATS.items():
        n = sum(1 for s in sats.values() if s['prn'][0] == c and 'C1C-C5Q' in s['pairs'])
        if n < need:
            problems.append(f'only {n} {CONSTELLATIONS[c]} satellites with C1C-C5Q (need {need})')
    for s in sats.values():
        for p, v in s['pairs'].items():
            if abs(v['dsb_ns']) > MAX_ABS_NS:
                problems.append(f"{s['prn']} {p} |DSB| {v['dsb_ns']} ns > {MAX_ABS_NS}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='sat_biases.json')
    ap.add_argument('--local', nargs='*', help='parse local Bias-SINEX files instead of downloading')
    a = ap.parse_args()

    if a.local:
        files = []
        for p in a.local:
            raw = open(p, 'rb').read()
            if raw[:2] == b'\x1f\x8b':
                raw = gzip.decompress(raw)
            m = re.search(r'(\d{4})(\d{3})0000', os.path.basename(p))
            day = (dt.date(int(m.group(1)), 1, 1) + dt.timedelta(days=int(m.group(2)) - 1)).isoformat() if m else os.path.basename(p)
            files.append((day, os.path.abspath(p), raw.decode('ascii', errors='replace')))
    else:
        print(f'downloading up to {N_DAYS} recent daily files from {BASE}', file=sys.stderr)
        files = download_recent(N_DAYS, LOOKBACK_DAYS)
    if not files:
        sys.exit('no bias files found; nothing written')

    sats = build(files)
    probs = check(sats)
    if probs:
        sys.exit('sanity check failed, nothing written:\n  ' + '\n  '.join(probs))

    days = sorted(f[0] for f in files)
    doc = dict(
        schema_version=SCHEMA_VERSION,
        table_id=f"CAS-{days[0]}_{days[-1]}-n{len(days)}",
        generated_utc=dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z'),
        source=dict(provider='CAS (Chinese Academy of Sciences) multi-GNSS DCB, rapid daily',
                    base_url=BASE, files=[f[1] for f in files]),
        data_start=days[0], data_end=days[-1],
        convention=dict(
            dsb='dsb_ns = DSB(OBS1 - OBS2) as published in Bias-SINEX, nanoseconds',
            correction='correction_ns = sign * dsb_ns = satellite contribution to the (L5 - L1) code delay',
            apply='corrected_delay_ns = raw_delay_ns - correction_ns - receiver_bias_ns',
            sign=BIAS_SIGN,
            tecu_per_ns=2.3275,
            primary_pair='C1C-C5Q'),
        satellites=sorted(sats.values(), key=lambda s: (s['constellation'], s['svid'])))

    # Avoid churn: keep the old file if satellite values are unchanged
    if os.path.exists(a.out):
        try:
            old = json.load(open(a.out))
            if old.get('satellites') == doc['satellites'] and old.get('convention') == doc['convention']:
                print('values unchanged; leaving file as is', file=sys.stderr)
                return
        except (OSError, ValueError):
            pass
    with open(a.out, 'w') as f:
        json.dump(doc, f, indent=2)
        f.write('\n')
    nG = sum(1 for s in sats.values() if s['prn'][0] == 'G')
    nE = sum(1 for s in sats.values() if s['prn'][0] == 'E')
    print(f'wrote {a.out}: {nG} GPS, {nE} Galileo satellites, {doc["table_id"]}', file=sys.stderr)


if __name__ == '__main__':
    main()
