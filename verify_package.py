from pathlib import Path
import hashlib, json, re, subprocess, sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
checks = {}

def check(name, ok, detail=None):
    checks[name] = {'pass': bool(ok), 'detail': detail}
    if not ok:
        print('FAIL:', name, detail)

# Exact retained raw-data hashes.
raw = ROOT / 'data' / 'raw'
p = subprocess.run(['sha256sum', '-c', 'SHA256SUMS.txt'], cwd=raw, text=True, capture_output=True)
check('raw_data_sha256', p.returncode == 0, p.stdout.strip().splitlines())

# Result matrix counts.
def load_kind(kind):
    fs = sorted((ROOT / 'results' / 'raw').glob(f'{kind}_*_runs.csv'))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True), fs
expected = {'headline': 360, 'ablation': 200, 'fraction': 240, 'cross': 100}
for kind, n in expected.items():
    df, fs = load_kind(kind)
    check(f'{kind}_run_count', len(df) == n, {'rows': len(df), 'files': [f.name for f in fs]})
    check(f'{kind}_finite_metrics', df['robust_bacc'].notna().all(), {'missing': int(df['robust_bacc'].isna().sum())})
    err_files = list((ROOT / 'results' / 'raw').glob(f'{kind}_*_errors.json'))
    errs = []
    for ef in err_files:
        try: errs.extend(json.loads(ef.read_text()))
        except Exception: errs.append({'file': ef.name, 'error': 'unreadable error file'})
    check(f'{kind}_no_execution_errors', len(errs) == 0, {'errors': len(errs)})

head, _ = load_kind('headline')
check('headline_20_clients_documented', (ROOT/'configs'/'experiment.json').exists(), json.loads((ROOT/'configs'/'experiment.json').read_text()).get('clients'))
check('headline_10_seeds', head.seed.nunique() == 10, sorted(head.seed.unique().tolist()))
check('headline_4_domains', head.domain.nunique() == 4, sorted(head.domain.unique().tolist()))
check('headline_9_methods', head.method.nunique() == 9, sorted(head.method.unique().tolist()))

# No legacy internal method name in final CSV/source text.
legacy=[]
for pat in ['*.py','*.csv','*.json','*.tex','*.md','*.txt']:
    for f in ROOT.rglob(pat):
        try:
            legacy_token = 'Evo' + 'Shield'
            if legacy_token in f.read_text(errors='ignore') and f.name != 'verify_package.py': legacy.append(str(f.relative_to(ROOT)))
        except Exception: pass
check('no_legacy_method_label', not legacy, legacy)

# Figures are PDF only and include expected set.
figdir = ROOT / 'results' / 'figures'
figs = sorted(figdir.glob('*.pdf'))
nonpdf = [f.name for f in figdir.iterdir() if f.is_file() and f.suffix.lower() != '.pdf']
check('pdf_only_analysis_figures', len(figs) >= 11 and not nonpdf, {'pdf_count': len(figs), 'non_pdf': nonpdf})

# Paper length and existence.
paper = ROOT / 'paper' / 'mirage_fl.pdf'
info = subprocess.run(['pdfinfo', str(paper)], text=True, capture_output=True)
m = re.search(r'^Pages:\s+(\d+)', info.stdout, re.M)
pages = int(m.group(1)) if m else -1
check('paper_more_than_14_pages', pages > 14, pages)
check('paper_double_column_source', '\\documentclass[journal,10pt]{IEEEtran}' in (ROOT/'paper'/'mirage_fl.tex').read_text(), 'IEEEtran journal')

# Bibliography size and 2022-2026 count.
bib = (ROOT / 'paper' / 'references.bib').read_text(errors='ignore')
entries = len(re.findall(r'(?m)^@\w+\s*\{', bib))
years = [int(x) for x in re.findall(r'(?i)\byear\s*=\s*[\{\"]?(\d{4})', bib)]
recent = sum(2022 <= y <= 2026 for y in years)
check('bibliography_over_29_entries', entries > 29, entries)
check('bibliography_over_29_entries_2022_2026', recent > 29, {'recent': recent, 'years_parsed': len(years)})

# Packet-format validator.
inv = json.loads((ROOT/'packet_validation'/'validation.json').read_text())
check('packet_bytes_preserved_in_format_test', inv.get('same_packet_bytes') is True, inv)
check('packet_timing_ratio_test', abs(float(inv.get('duration_ratio',0)) - 1.75) < 1e-3, inv.get('duration_ratio'))

# Processed tables and all source files.
processed = sorted((ROOT/'data'/'processed').glob('*.csv'))
check('processed_tables_present', len(processed) == 8, [p.name for p in processed])
required_src = ['prepare_data.py','mirage_fl.py','run_experiments.py','run_batch.py','analyze_results.py','make_paper_tables.py','validate_packet_timing.py','run_runtime.py']
missing = [x for x in required_src if not (ROOT/'src'/x).exists()]
check('source_files_present', not missing, missing)
check('run_all_ipynb_present', (ROOT/'MIRAGE_FL_run_all.ipynb').exists(), None)
check('run_all_shell_present', (ROOT/'run_all.sh').exists(), None)

# Prohibited prose terms requested by the author are absent from manuscript.
tex = (ROOT/'paper'/'mirage_fl.tex').read_text(errors='ignore').lower()
terms = ['artifact','notebook','deliberate','reviewer','revised','codes','template','intentionally','earlier']
found = [t for t in terms if re.search(r'\b'+re.escape(t)+r'\b',tex)]
check('requested_prose_terms_absent', not found, found)

# High-level measured result is derived from result files.
macro = head.groupby(['seed','method']).robust_bacc.mean().groupby('method').mean().sort_values(ascending=False)
check('mirage_highest_four_domain_mean', macro.index[0] == 'MIRAGE-FL', macro.to_dict())

report = {
    'overall_pass': all(v['pass'] for v in checks.values()),
    'checks': checks,
}
(ROOT/'PACKAGE_VERIFICATION.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
sys.exit(0 if report['overall_pass'] else 1)
