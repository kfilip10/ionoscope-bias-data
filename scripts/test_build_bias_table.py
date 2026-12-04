"""Unit tests for build_bias_table.py. Run: python -m unittest scripts/test_build_bias_table.py"""
import gzip, json, os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(__file__))
import build_bias_table as b

HDR = """%=BIA 1.00 CAS 2026:335:00000 CAS 2026:334:00000 2026:335:00000 R 00000000
+BIAS/SOLUTION
*BIAS SVN_ PRN STATION__ OBS1 OBS2 BIAS_START____ BIAS_END______ UNIT __ESTIMATED_VALUE____ _STD_DEV___
"""
FTR = "-BIAS/SOLUTION\n%=ENDBIA\n"


def line(kind, svn, prn, sta, o1, o2, val, std, unit='ns'):
    return (f" {kind:<4} {svn:<4} {prn:<3} {sta:<9} {o1:<4} {o2:<4} 2026:334:00000 2026:335:00000 "
            f"{unit:<4} {val:>21.4f} {std:>11.4f}\n")


def make_file(day_shift=0.0, n_gps=20, n_gal=20):
    body = ''
    for i in range(1, n_gps + 1):
        body += line('DSB', f'G{60+i:03d}', f'G{i:02d}', '', 'C1C', 'C5Q', -2.0 + 0.1 * i + day_shift, 0.02)
        body += line('DSB', f'G{60+i:03d}', f'G{i:02d}', '', 'C1C', 'C1W', 0.5, 0.01)
    for i in range(1, n_gal + 1):
        body += line('DSB', f'E{200+i:03d}', f'E{i:02d}', '', 'C1C', 'C5Q', 1.0 - 0.1 * i + day_shift, 0.03)
    # station (receiver) bias line must be ignored
    body += line('DSB', '', 'G01', 'ALGO00CAN', 'C1C', 'C5Q', 99.0, 0.1)
    return HDR + body + FTR


class T(unittest.TestCase):
    def test_parse_and_skip_station(self):
        recs = b.parse_bsx(make_file())
        self.assertTrue(all(r['ns'] != 99.0 for r in recs))
        pv = b.pair_values(recs)
        self.assertAlmostEqual(pv[('G05', 'C1C-C5Q')][0], -1.5)
        self.assertAlmostEqual(pv[('E03', 'C1C-C5Q')][0], 0.7)

    def test_reversed_pair(self):
        txt = HDR + line('DSB', 'G070', 'G10', '', 'C5Q', 'C1C', 1.25, 0.02) + FTR
        pv = b.pair_values(b.parse_bsx(txt))
        self.assertAlmostEqual(pv[('G10', 'C1C-C5Q')][0], -1.25)

    def test_osb_fallback(self):
        txt = HDR + (f" OSB  G070 G10           C1C      2026:334:00000 2026:335:00000 ns   {2.0:>21.4f} {0.01:>11.4f}\n"
                     f" OSB  G070 G10           C5Q      2026:334:00000 2026:335:00000 ns   {3.5:>21.4f} {0.01:>11.4f}\n") + FTR
        pv = b.pair_values(b.parse_bsx(txt))
        self.assertAlmostEqual(pv[('G10', 'C1C-C5Q')][0], -1.5)

    def test_end_to_end_median_sign_and_checks(self):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for k, shift in enumerate((0.0, 0.2, -0.1)):
                p = os.path.join(d, f'CAS0MGXRAP_2026{330+k:03d}0000_01D_01D_DCB.BSX.gz')
                with gzip.open(p, 'wt') as f:
                    f.write(make_file(shift))
                paths.append(p)
            out = os.path.join(d, 'sat_biases.json')
            r = subprocess.run([sys.executable, b.__file__, '--out', out, '--local', *paths],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            doc = json.load(open(out))
            g05 = next(s for s in doc['satellites'] if s['prn'] == 'G05')['pairs']['C1C-C5Q']
            self.assertAlmostEqual(g05['dsb_ns'], -1.5)            # median of -1.5,-1.3,-1.6
            self.assertAlmostEqual(g05['correction_ns'], 1.5)      # default sign -1
            self.assertEqual(g05['n_days'], 3)
            self.assertEqual(doc['data_start'], '2026-11-26')

    def test_sanity_failure_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'CAS0MGXRAP_20263300000_01D_01D_DCB.BSX')
            with open(p, 'w') as f:
                f.write(make_file(n_gps=5))
            out = os.path.join(d, 'sat_biases.json')
            r = subprocess.run([sys.executable, b.__file__, '--out', out, '--local', p],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(os.path.exists(out))


if __name__ == '__main__':
    unittest.main()
