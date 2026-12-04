#!/usr/bin/env python3
"""Verify Ionoscope satellite-bias handling end to end.

Subcommands
  table  TABLE.json                 Sanity-check the bias table and print values to spot-check by hand.
  sign   TABLE.json EXPORT.csv [EXPORT.csv ...]
                                    Decide whether the table's sign convention is right from one or more
                                    session exports (raw signalDelayNanos / phaseDelayNanos, uncorrected).
  app    EXPORT.csv TABLE.json      Check that the app applied the table exactly as specified and that
                                    location/altitude logging is healthy. Exit code 1 on any FAIL.

Requires: python 3.9+, pandas, numpy.
"""
import argparse, json, sys
import numpy as np, pandas as pd

C_M_PER_NS = 0.299792458
F1, F5 = 1575.42e6, 1176.45e6
K = (F1**2 * F5**2) / (40.3 * (F1**2 - F5**2)) * C_M_PER_NS / 1e16      # TECU per ns, about 2.3275
RE, H = 6371.0, 350.0
GOOD, WARN, BAD = 'PASS', 'WARN', 'FAIL'
results = []


def report(status, msg):
    results.append(status)
    print(f'[{status}] {msg}')


def load_table(path):
    doc = json.load(open(path))
    rows = []
    for s in doc['satellites']:
        for pair, v in s['pairs'].items():
            rows.append(dict(sv=s['prn'], constellation=s['constellation'], pair=pair, **v))
    return doc, pd.DataFrame(rows)


def load_export(path):
    df = pd.read_csv(path, low_memory=False)
    df['sv'] = df.constellation.map({'GPS': 'G', 'GALILEO': 'E'}) + df.svId.astype(int).astype(str).str.zfill(2)
    df['t'] = (df.batchTimestamp - df.batchTimestamp.min()) / 1000.0
    z = np.cos(np.radians(df.elevationDegrees)) * RE / (RE + H)
    df['M'] = 1 / np.sqrt(1 - z**2)
    return df


def pair_for(df, default='C1C-C5Q'):
    if 'biasCodePair' in df and df.biasCodePair.notna().any():
        return df.biasCodePair.fillna(default)
    return pd.Series(default, index=df.index)


def xsat_spread(df, col):
    """Median over 30-s bins of the std of VTEC across satellites of the same constellation."""
    x = df.dropna(subset=[col]).assign(tb=lambda z: z.t // 30)
    m = x.groupby(['constellation', 'tb', 'sv'])[col].mean().reset_index()
    g = m.groupby(['constellation', 'tb'])[col]
    s = g.std()[g.size() >= 2]
    return s.median(), len(s)


# ---------------------------------------------------------------- table
def cmd_table(a):
    doc, T = load_table(a.table)
    print(f"table_id {doc['table_id']}  generated {doc['generated_utc']}  data {doc['data_start']}..{doc['data_end']}")
    print(f"sign {doc['convention']['sign']}  rule: {doc['convention']['apply']}")
    p = T[T.pair == 'C1C-C5Q']
    for c in ('GPS', 'GALILEO'):
        n = (p.constellation == c).sum()
        report(GOOD if n >= 15 else BAD, f'{c}: {n} satellites with C1C-C5Q')
    report(GOOD if p.dsb_ns.abs().max() < 50 else BAD, f'max |DSB| {p.dsb_ns.abs().max():.2f} ns')
    ok = np.allclose(T.correction_ns, doc['convention']['sign'] * T.dsb_ns, atol=1e-3)
    report(GOOD if ok else BAD, 'correction_ns = sign x dsb_ns for every entry')
    sp = T.day_spread_ns.dropna()
    if len(sp):
        report(GOOD if sp.max() < 1.0 else WARN, f'day-to-day spread: median {sp.median():.2f} ns, max {sp.max():.2f} ns')
    print('\nSpot-check these against the source file (search the PRN and pair in the .BSX):')
    print(p.sample(min(4, len(p)), random_state=1)[['sv', 'pair', 'dsb_ns', 'correction_ns', 'n_days']].to_string(index=False))
    print('source files:', *doc['source']['files'], sep='\n  ')


# ---------------------------------------------------------------- sign
def cmd_sign(a):
    """Regress each arc's bias-laden offset on the table correction.

    Within one constellation and 30-s bin, every satellite sees nearly the same vertical TEC and the same
    receiver bias, so a satellite's deviation from the bin median is its own satellite bias plus leveling
    error. If the raw delay contains +correction_ns (table sign right), the slope of deviation vs
    correction is +1. If the sign is wrong it is -1. Leveling errors only add scatter.
    """
    doc, T = load_table(a.table)
    corr = T.set_index(['sv', 'pair']).correction_ns
    arcs = []
    for i, path in enumerate(a.exports):
        df = load_export(path)
        df['corr_ns'] = corr.reindex(pd.MultiIndex.from_arrays([df.sv, pair_for(df)])).values
        use_phase = 'phaseDelayNanos' in df and df.phaseDelayNanos.notna().sum() > 1000
        base = 'phaseDelayNanos' if use_phase else 'signalDelayNanos'
        d = df.dropna(subset=[base, 'corr_ns']).copy()
        if use_phase and 'phasePublished' in d:
            d = d[d.phasePublished == 1]
        d['v'] = d[base] / d.M
        d['cv'] = d.corr_ns / d.M
        d['tb'] = d.t // 30
        grp = d.groupby(['constellation', 'tb'])
        d = d[grp.sv.transform('nunique') >= 2]
        d['dev'] = d.v - d.groupby(['constellation', 'tb']).v.transform('median')
        d['cvd'] = d.cv - d.groupby(['constellation', 'tb']).cv.transform('median')
        arc = d.phaseArcId if (use_phase and 'phaseArcId' in d) else d.sv
        A = d.groupby([d.constellation, arc]).agg(dev=('dev', 'mean'), cv=('cvd', 'mean'), n=('dev', 'size')).reset_index()
        A['group'] = f'{i}-' + A.constellation
        arcs.append(A)
        print(f'{path}: {base}, {len(A)} arcs, {d.sv.nunique()} SVs')
    A = pd.concat(arcs)
    A = A[A.n >= 60]
    for col in ('dev', 'cv'):
        A[col] = A[col] - A.groupby('group')[col].transform('mean')
    if len(A) < 4 or A.cv.std() == 0:
        report(WARN, 'too few overlapping arcs to test the sign; add more sessions')
        return
    w = np.sqrt(A.n)
    slope = np.sum(w * A.cv * A.dev) / np.sum(w * A.cv**2)
    resid = A.dev - slope * A.cv
    dof = max(len(A) - A.group.nunique() - 1, 1)
    se = np.sqrt(np.sum(w * resid**2) / dof / np.sum(w * A.cv**2))
    print(f'  slope of arc deviation vs table correction: {slope:+.2f} +/- {se:.2f}  ({len(A)} arcs)')
    print('  expected +1 if the sign is right, -1 if it is flipped, about 0 if the table is unrelated to the data')
    MIN_ARCS = 30
    if len(A) < MIN_ARCS:
        report(WARN, f'only {len(A)} arcs; need {MIN_ARCS}+ for a decision. Pass more session exports.')
    elif (slope + 1) / se > 4 and abs(slope - 1) < 2 * se:
        report(GOOD, f"sign {doc['convention']['sign']} is correct (flipped hypothesis rejected at {(slope + 1) / se:.1f} sigma)")
    elif (1 - slope) / se > 4 and abs(slope + 1) < 2 * se:
        report(BAD, f"sign is FLIPPED (correct hypothesis rejected at {(1 - slope) / se:.1f} sigma): "
                    f"rerun the workflow with bias_sign={-doc['convention']['sign']}")
    else:
        report(WARN, 'inconclusive: add sessions, or check the signal pair (C5Q vs C5X) and PRN mapping')


# ---------------------------------------------------------------- app
def cmd_app(a):
    doc, T = load_table(a.table)
    df = load_export(a.export)
    need = ['biasEnabled', 'satBiasNs', 'rxBiasNs', 'biasAppliedNs', 'biasTableId', 'stecCodeTecu']
    miss = [c for c in need if c not in df]
    if miss:
        report(BAD, f'export is missing columns {miss}')
        return
    en = df.biasEnabled == 1
    report(GOOD if en.any() else WARN, f'{en.mean():.0%} of rows have biasEnabled=1')
    ids = df.loc[en, 'biasTableId'].dropna().unique()
    if len(ids) == 1:
        report(GOOD if ids[0] == doc['table_id'] else BAD,
               f"one table per session: {ids[0]} (file under test: {doc['table_id']})")
    elif len(ids) > 1:
        report(BAD, f'table changed mid-session: {list(ids)}')

    corr = T.set_index(['sv', 'pair']).correction_ns
    key = pd.MultiIndex.from_arrays([df.sv, pair_for(df)])
    df['expect_sat'] = corr.reindex(key).values

    e = df[en]
    have = e.expect_sat.notna()
    dsat = (e.satBiasNs - e.expect_sat).abs()
    nbad = (have & ~(dsat < 1e-3)).sum()
    report(GOOD if nbad == 0 else BAD, f'satBiasNs matches the table on {(have.sum() - nbad)}/{have.sum()} rows')
    orphan = e[~have]
    report(GOOD if orphan.satBiasNs.isna().all() else BAD,
           f'{orphan.sv.nunique()} SVs not in table ({", ".join(sorted(orphan.sv.unique())) or "none"}): '
           'satBiasNs must be empty for them')
    if a.rx_gps is not None or a.rx_gal is not None:
        exp_rx = df.constellation.map({'GPS': a.rx_gps or 0.0, 'GALILEO': a.rx_gal or 0.0})
        ok = (df.rxBiasNs - exp_rx).abs().max() < 1e-3
        report(GOOD if ok else BAD, 'rxBiasNs equals the receiver-bias settings you passed')
    per = df.groupby('constellation').rxBiasNs.nunique()
    report(GOOD if (per <= 1).all() else BAD, f'rxBiasNs constant per constellation: {df.groupby("constellation").rxBiasNs.first().to_dict()}')

    total = df.satBiasNs.fillna(0) + df.rxBiasNs.fillna(0)
    ok = (df.biasAppliedNs - total).abs().max() < 1e-3
    report(GOOD if ok else BAD, 'biasAppliedNs = satBiasNs + rxBiasNs on every row')
    off = df[~en]
    if len(off):
        report(GOOD if off.satBiasNs.isna().all() else BAD, 'satellite bias not applied when biasEnabled=0')

    exp = K * (df.signalDelayNanos - df.biasAppliedNs)
    err = (df.stecCodeTecu - exp).abs()
    report(GOOD if (err < 0.01 + 1e-4 * exp.abs()).all() else BAD,
           f'stecCodeTecu = K x (signalDelayNanos - biasAppliedNs)  (max err {err.max():.4f} TECU)')
    if 'stecPhaseTecu' in df and df.stecPhaseTecu.notna().any():
        p = df.dropna(subset=['stecPhaseTecu', 'phaseDelayNanos'])
        exp = K * (p.phaseDelayNanos - p.biasAppliedNs)
        err = (p.stecPhaseTecu - exp).abs()
        report(GOOD if (err < 0.01 + 1e-4 * exp.abs()).all() else BAD,
               f'stecPhaseTecu = K x (phaseDelayNanos - biasAppliedNs)  (max err {err.max():.4f} TECU)')

        p = p.assign(vt_raw=K * p.phaseDelayNanos / p.M, vt=p.stecPhaseTecu / p.M)
        s_raw, _ = xsat_spread(p, 'vt_raw'); s_cor, _ = xsat_spread(p, 'vt')
        report(GOOD if s_cor < s_raw else WARN,
               f'within-constellation VTEC spread {s_raw:.1f} -> {s_cor:.1f} TECU after correction')
        report(GOOD if (p.vt < 0).mean() < 0.05 else WARN, f'{(p.vt < 0).mean():.0%} of published VTEC < 0 '
               '(stays high until receiver biases are calibrated)')

    # -------- location and altitude
    print('\nLocation / altitude')
    alt = pd.to_numeric(df.get('altitude'), errors='coerce')
    if alt is None:
        report(BAD, 'no altitude column')
    else:
        sentinel = (alt == -1).mean()
        report(GOOD if sentinel == 0 else BAD, f'{sentinel:.0%} of rows have altitude == -1 (sentinel; use empty instead)')
        report(GOOD if alt.notna().mean() > 0.95 else BAD, f'{alt.notna().mean():.0%} of rows have an altitude')
        v = alt.dropna()
        if len(v):
            report(GOOD if v.between(-200, 5000).all() else WARN,
                   f'altitude range {v.min():.1f} .. {v.max():.1f} m, {v.nunique()} distinct values')
            report(GOOD if (v != v.round()).any() else WARN, 'altitude is not integer-truncated')
    if 'locationTimeMs' in df:
        age = (df.batchTimestamp - df.locationTimeMs) / 1000
        nfix = df.locationTimeMs.nunique()
        report(GOOD if nfix > 1 else BAD, f'{nfix} distinct location fixes in session')
        report(GOOD if age.max() < 600 else WARN, f'location fix age: median {age.median():.0f} s, max {age.max():.0f} s')
    else:
        report(WARN, 'no locationTimeMs column; cannot tell whether location is refreshed')
    if 'locationProvider' in df:
        print('  providers:', df.locationProvider.value_counts(dropna=False).to_dict())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('table'); s.add_argument('table')
    s = sub.add_parser('sign'); s.add_argument('table'); s.add_argument('exports', nargs='+')
    s = sub.add_parser('app'); s.add_argument('export'); s.add_argument('table')
    s.add_argument('--rx-gps', type=float); s.add_argument('--rx-gal', type=float)
    a = ap.parse_args()
    {'table': cmd_table, 'sign': cmd_sign, 'app': cmd_app}[a.cmd](a)
    n_fail = results.count(BAD)
    print(f'\n{results.count(GOOD)} pass, {results.count(WARN)} warn, {n_fail} fail')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
