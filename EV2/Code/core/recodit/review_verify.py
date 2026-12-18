"""Self-contained reviewer checks from the anonymous archive extraction."""
import argparse
import bisect
from fractions import Fraction
from hashlib import file_digest
import json
from math import comb, ulp
from pathlib import Path
import subprocess
import sys

from .paper_tables import MARGINS, pick, read, save, sign

ROOT = Path(__file__).resolve().parents[1]
RGRID = tuple(r * 0.01 for r in range(100)) + (1.0,)
GUARD = Fraction(100 * 1012, 2**53 - 1012)
LEDGERS = {
    "aligned": "aligned.json",
    "crossed": "crossed.json",
}


def integrity():
    checksum_file = ROOT / "SHA256SUMS.txt"
    listed = set()
    for line in checksum_file.read_text().splitlines():
        sha, rel = line.split("  ", 1)
        path = ROOT / rel
        if rel in listed or path.resolve().parent != ROOT and ROOT not in path.resolve().parents:
            raise ValueError(f"invalid archive path {rel}")
        listed.add(rel)
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"checksum mismatch for {rel}")
    assert {"pyproject.toml", "recodit/review_verify.py", "results/primary.csv","joint_prefix.py","fitted.py"} <= listed

    return len(listed)


def grid(events, g, contract):
    """Independently interpolate using event prefixes and the standard library."""
    if events and events[0][0] != 1:
        raise ValueError("missing initial event")
    assert type(g) is int and 0 < g < 2**53
    assert all(type(k) is int and type(t) is int and 0 <= t <= min(k,g) and 0 < k < 2**53
               for k,t in events)
    assert all(k0 < k1 and t0 < t1 for (k0,t0),(k1,t1) in zip(events,events[1:]))
    out = [Fraction(0)] * (len(events)+1)
    best_n, best_d = 0, 1
    if contract == "R":
        for i in range(len(events)-1,-1,-1):
            k,t = events[i]
            if t * best_d > best_n * k:
                best_n,best_d = t,k
                out[i] = Fraction(t,k)
            else:
                out[i] = out[i+1]
        cut = [100*t for k,t in events]
        goals = [r*g for r in range(101)]
    else:
        best = 0.0
        for i in range(len(events)-1,-1,-1):
            k,t = events[i]
            best = max(best,t/(float(k)+ulp(1.0)))
            out[i] = Fraction.from_float(best)
        cut = [t/g for k,t in events]
        goals = RGRID
    return [out[bisect.bisect_left(cut,goal)] for goal in goals]


def ledgers(out,root):
    expected = read(root / "records" / "exact_arithmetic_recheck.csv")
    records = []
    for measurement, relative in LEDGERS.items():
        for record in json.loads((root / "history" / relative).read_text()):
            case = f'{record["lineage"]}-{record["receiver"]}'
            assert record["cases"] == sum(comb(19,k) for k in range(9)) == 169766
            assert set(record["prefix"]) == {"same","cross"}
            for contract in ("R","C"):
                arms = {}
                for name, levels in record["prefix"].items():
                    assert len(levels) == 10
                    endpoints = []
                    for edge in ("lower","upper"):
                        total = 0
                        for level in levels:
                            events = level[edge]
                            assert level["gt"] == 1516
                            assert events[0][0] == 1 and events[-1][0] <= level["positions"]
                            total += sum(grid(events,1516,contract))
                        endpoints.append(total * Fraction(100,1010))
                    if contract == "C":
                        endpoints = [max(endpoints[0]-GUARD,0),min(endpoints[1]+GUARD,100)]
                    arms[name] = endpoints
                lower = arms["cross"][0]-arms["same"][1]
                upper = arms["cross"][1]-arms["same"][0]
                stored = pick(expected,measurement=measurement,case=case,contract=contract)
                assert lower == Fraction(stored["lower_fraction"])
                assert upper == Fraction(stored["upper_fraction"])
                margins = {f"direction_margin_{m}":sign(lower,upper,Fraction(m)) for m in MARGINS}
                assert all(v == int(stored[k]) for k,v in margins.items())
                records.append(dict(measurement=measurement,case=case,contract=contract,
                                    lower=str(lower),upper=str(upper),**margins))
    assert len(records) == len(expected) == 16
    save(out / "primary_certificates.csv", records)
    return len(records)//2


def arithmetic():
    bound = [(k,k) for k in range(1,36)]
    rp = sum(grid(bound,100,"R")) * Fraction(100,101)
    cp = sum(grid(bound,100,"C")) * Fraction(100,101)
    assert rp == Fraction(3600,101) and abs(float(cp)-3500/101) < 1e-13
    assert abs(float(rp-cp)-100/101) < 1e-13
    for r,goal in enumerate(RGRID):
        assert bisect.bisect_left([t/1516 for t in range(1517)],goal) == -(-r*1516//100)
    assert sign(Fraction(-2), Fraction(-1), Fraction(1)) == -1
    assert sign(Fraction(-2), Fraction(-99999,100000), Fraction(1)) == 0
    assert sign(Fraction(-1), Fraction(0)) == 0
    return {"boundary_R":str(rp),"boundary_C_points":float(cp),"agreement_recall_gates":101}


def run(command, *, check=True, capture=False):
    print("+", " ".join(map(str,command)),flush=True)
    return subprocess.run(command, cwd=ROOT, check=check, capture_output=capture,text=True)


def native(out):
    library = out / "libmatch.so"
    run(["g++","-O3","-std=c++17","-shared","-fPIC","recodit/native/match.cpp",
         "recodit/native/paired_group.cpp","-o",str(library)])
    return library


PUBLIC=('quick','boundaries','synthetic_core','component_certificate','native_fixture','official_coco','paper_tables','mechanism')
def task(name,out,opts):
    py=sys.executable
    if not __debug__: raise RuntimeError('enable Python assertions')
    if name=='quick':
        return dict(files=integrity(),math=arithmetic())
    if name=='boundaries':
        run([py,'-m','unittest','discover','-s','tests','-p','test_events.py','-v'])
        import os, csv
        env=dict(os.environ,PYTHONPATH=str(ROOT),STUDY_OUTPUT=str(out/'safety'))
        for args in [['studies/numerics.py'],['studies/density.py','test']]:
            subprocess.run([py,*args],cwd=ROOT,env=env,check=True)
        counts={}
        for f,n in [('boundary/SCORE_PRECISION_REGRESSION',27), ('boundary/IOU_NUMERICAL_REGRESSION',42),
                    ('boundary/PREFIX_LEDGER_VALIDATION',31), ('competition/NODE_BUDGET_FALLBACK_TESTS',10)]:
            with (out/'safety'/(f+'.csv')).open() as h: rows=list(csv.DictReader(h))
            assert len(rows)==n and all(v.get('passed','1')=='1' and v.get('violations','0')=='0' for v in rows)
            counts[f]=len(rows)
        return counts
    if name=='paper_tables':
        import matplotlib
        run([py,'paper.py',str(out)])
        run([py,'-m','ablation.displays',str(out)])
        counts=dict(figures=len(list(out.glob('*.pdf'))),tables=len(list(out.glob('*.tex'))))
        assert counts==json.loads((ROOT/'EXPECTED_OUTPUTS.json').read_text())['paper_tables']
        return counts
    if name=='mechanism':
        run([py,'-m','ablation.synthetic',str(out)])
        rows=read(out/'mechanism_tests.csv')
        counts=dict(fixtures=len(rows[:74]),choices=sum(int(r['choices']) for r in rows[:74]),
                    methods=int(rows[0]['methods']),
                    regressions=len(rows[74:]),extra_choices=sum(int(r['choices']) for r in rows[74:]),
                    groups=len(set(r['contrast_group'] for r in rows if r['contrast_group'])),
                    violations=sum(int(r['violations']) for r in rows))
        assert all(int(r['methods'])==counts['methods'] for r in rows)
        assert counts==json.loads((ROOT/'EXPECTED_OUTPUTS.json').read_text())['mechanism']
        return counts
    if name=='component_certificate':
        run([py,'stress.py'])
        run([py,'fallback.py'])
    if name=='optimization':
        if not opts.input or not opts.ordinary_gt or not (opts.input/'inputs'/'common.npz').is_file():raise FileNotFoundError('controlled directory and attestation required')
        run([py,'optimization.py',str(opts.input.resolve()),str(out),'--ordinary-gt'])
    if name=='ledgers':
        if not opts.input or not (opts.input/'events').is_dir():raise FileNotFoundError('controlled event directory required')
        run([py,'verify_events.py',str(opts.input.resolve()),str(out)])
    if name=='native_fixture':
        run([py,'-m','recodit.review_fixture','--library',str(native(out)),'--out',str(out/'generated_fixture.json')])
    if name=='synthetic_core':
        run([py,'core_tests.py',str(out)])
    if name=='official_coco':
        run([py,'-m','unittest','discover','-s','tests','-v'])
        run([py,'-m','scripts.verify_synthetic','--out',str(out/'synthetic_results.csv')])
        run([py,'numerical_audit.py',str(out)])
    if name=='fitted':
        if not opts.input or not opts.input.is_file() or not opts.ordinary_gt:
            raise FileNotFoundError('authorized fitted NPZ and --ordinary-gt required')
        run([py,'fitted.py',str(opts.input.resolve()),str(out),'--ordinary-gt']+(['--joint'] if opts.joint else []))
def main():
    if not __debug__: raise RuntimeError("do not disable checks")
    import shutil,importlib.util
    p=argparse.ArgumentParser()
    p.add_argument('--level',choices=PUBLIC+('all_public','fitted','ledgers','optimization'),default='quick')
    p.add_argument('--out',type=Path,default=Path('verified'))
    p.add_argument('--input',type=Path)
    p.add_argument('--joint',action='store_true')
    p.add_argument('--ordinary-gt',action='store_true')
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    status={k:'NOT RUN' for k in (*PUBLIC,'fitted','ledgers','optimization')}
    detail={}
    for k in PUBLIC if a.level=='all_public' else [a.level]:
        try:
            if k=='native_fixture' and not shutil.which('g++'):raise FileNotFoundError('g++')
            if k=='official_coco' and not importlib.util.find_spec('pycocotools'):raise ModuleNotFoundError('pycocotools')
            detail[k]=task(k,out,a)
            status[k]='PASS'
        except Exception as e:
            status[k]='BLOCKED' if isinstance(e,(FileNotFoundError,ModuleNotFoundError)) else 'FAIL'
            detail[k]=str(e)
    s=json.dumps(dict(status=status,detail=detail,controlled_data='RUN' if a.level in ('fitted','ledgers','optimization') else 'SKIP'),indent=2)
    (out/'verification.json').write_text(s+'\n')
    print(s)
    if any(v in ('FAIL','BLOCKED') for v in status.values()):sys.exit(2)
if __name__=='__main__':main()
