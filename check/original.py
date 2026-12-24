"""Run the original unbounded program in a temporary directory, stopping at 2 s."""
import math
from pathlib import Path
from subprocess import Popen, PIPE
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
for path in sorted((ROOT/'mnplt_sim-main/model').rglob('*.urdf')):
    n = sum(j.get('type') != 'fixed' for j in ET.parse(path).getroot().findall('joint'))
    if n < 4:
        print(path.name, 'skipped: unsafe logging with <4 active joints. See asan.log')
        continue
    with TemporaryDirectory(dir=ROOT/'logs') as td:
        with Popen([ROOT/'build/mnplt_sim', path], cwd=td, stdout=PIPE,
                   stderr=PIPE, text=True) as p:
            for line in p.stdout:
                if line.startswith('===') and float(line[3:]) > 2:
                    break
            if p.poll() is None:
                p.terminate()
            _, err = p.communicate(timeout=3)
            print(path.relative_to(ROOT), 'active joints:', n, err[:180])
        for filename in ['qm','com','base_pos','act','ee_pos']:
            rows = (Path(td)/(filename+'.txt')).read_text().splitlines()[:2000]
            values = [list(map(float, row.split(','))) for row in rows]
            bad = next((v[0] for v in values if not all(map(math.isfinite,v))),None)
            print(f'{filename:>10s}: {len(rows)} steps, first nonfinite={bad}, last={rows[-1][:165]}')
            assert len(rows) == 2000 and len(values[-1]) == (n+1 if filename=='qm' else 5 if filename=='act' else 4)
