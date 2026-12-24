import csv
from datetime import datetime
from collections import Counter
from pathlib import Path

from .common import CLASSES, SETTINGS, write_csv

FIELDS = ('path', 'class', 'speed', 'brake', 'acquisition_id', 'specimen_id')


def inventory(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    rows = []
    for label in CLASSES:
        for speed, brake in sorted(SETTINGS):
            directory = root / label / f'{speed}-{brake}'
            files = sorted(directory.glob('*.csv'), key=lambda f:f.stem[-14:])
            if not files:
                raise ValueError(f'No CSV records: {directory}')
            for ordinal,p in enumerate(files,1):
                stamp=datetime.strptime(p.stem[-14:],'%Y%m%d%H%M%S').isoformat()
                rel = p.relative_to(root).as_posix()
                rows.append(dict(path=rel, **{'class': label}, speed=speed, brake=brake,
                                 acquisition_id=rel, specimen_id='',recording_time=stamp,recording_order=ordinal,channels='1,2,3,4'))
    return rows


def template(cfg):
    path = cfg['mapping']
    if path.exists():
        raise FileExistsError(f'Mapping already exists: {path}. Preserve existing specimen assignments.')
    rows = inventory(cfg['self_root'])
    write_csv(path, [{k:r[k] for k in FIELDS} for r in rows], FIELDS)
    print(f'{len(rows)} records. Complete specimen_id from the physical acquisition log: {path}')


def validated(cfg):
    expected = {r['path']: r for r in inventory(cfg['self_root'])}
    with cfg['mapping'].open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(FIELDS) <= set(reader.fieldnames or []):
            raise ValueError(f'Mapping requires columns {FIELDS}')
        rows = list(reader)
    if len(rows) != len(expected) or {r['path'] for r in rows} != set(expected):
        raise ValueError('Mapping must cover every inventoried raw CSV exactly once.')
    ids = set()
    log=cfg['mapping'].with_name('acquisition_log.csv')
    has_log=log.exists()
    if has_log:
        with log.open(encoding='utf-8-sig',newline='') as f:
            raw=list(csv.DictReader(f))
        evidence={item['path']:item for item in raw}
        if len(evidence)!=len(raw) or set(evidence)!=set(expected):
            raise ValueError('Acquisition log must match all CSV paths one-to-one')
    counts = Counter()
    for r in rows:
        original = expected[r['path']]
        for field in ('class', 'speed', 'brake', 'acquisition_id'):
            if str(r[field]) != str(original[field]):
                raise ValueError(f'Invalid {field}: {r["path"]}')
        r['speed'], r['brake'] = int(r['speed']), int(r['brake'])
        s = r['specimen_id'].strip()
        if s in ('1', '2', '3'):
            s = s.zfill(2)  # Excel can strip leading zeros.
        if s not in ('01', '02', '03'):
            raise ValueError(f'Physical specimen ID missing/invalid: {r["path"]}. Fill mapping from verified acquisition records.')
        for key in ('recording_time','recording_order','channels'):
            r[key]=original[key]
        if int(s)!=min(3,1+(r['recording_order']-1)//60):
            raise ValueError(f"Specimen ID conflicts with chronological 60/60/rest assignment: {r['path']}")
        if has_log:
            record=evidence[r['path']]
            if (record['specimen_id'].strip().zfill(2)!=s or not record['recording_run'].strip() or
                any(str(r[k])!=record[k] for k in ('class','speed','brake','channels'))):
                raise ValueError(f"Conflicting acquisition log: {r['path']}")
            r['recording_run']=record['recording_run']
        r['specimen_id'] = s
        r['physical_id'] = f'{r["class"]}:{s}'
        if r['acquisition_id'] in ids:
            raise ValueError(f'Duplicate acquisition: {r["acquisition_id"]}')
        ids.add(r['acquisition_id'])
        counts[(r['class'], s, r['speed'], r['brake'])] += 1
    missing = [(c, s, a, b) for c in CLASSES for s in ('01','02','03') for a,b in SETTINGS if not counts[c,s,a,b]]
    if missing:
        raise ValueError(f'Missing verified specimen/setting groups: {missing[:12]}')
    return sorted(rows, key=lambda r: r['path'])


def splits(rows, outer, cfg):
    target = (cfg['target_speed'], cfg['target_brake'])
    held = f'{outer:02d}'
    dev = [r for r in rows if r['specimen_id'] != held and (r['speed'],r['brake']) != target]
    test = [r for r in rows if r['specimen_id'] == held and (r['speed'],r['brake']) == target]
    def disjoint(left,right):
        for key in ('physical_id','acquisition_id','path'):
            if {r[key] for r in left} & {r[key] for r in right}:
                raise ValueError(f'Leakage: {key}')
        if not left or not right or {r['class'] for r in left} != set(CLASSES) or {r['class'] for r in right} != set(CLASSES):
            raise ValueError('Missing a class in partition.')
    disjoint(dev,test)
    remaining = [f'{i:02d}' for i in (1,2,3) if i != outer]
    pairs = []
    for train_id in remaining:
        train = [r for r in dev if r['specimen_id'] == train_id]
        val = [r for r in dev if r['specimen_id'] != train_id]
        disjoint(train,val)
        pairs.append((train,val))
    return pairs,dev,test


def export_splits(cfg):
    rows = validated(cfg)
    for outer in (1,2,3):
        pairs,dev,test = splits(rows,outer,cfg)
        folder = cfg['output']/f'outer{outer}'/'partitions'
        for name,rr in [('innerA_train',pairs[0][0]),('innerA_val',pairs[0][1]),
                        ('innerB_train',pairs[1][0]),('innerB_val',pairs[1][1]),('refit',dev),('test',test)]:
            write_csv(folder/f'{name}.csv',rr)
        print(f'Outer {outer}: inner A {len(pairs[0][0])}/{len(pairs[0][1])}; refit {len(dev)}; test {len(test)} recordings')
