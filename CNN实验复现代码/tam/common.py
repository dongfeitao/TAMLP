import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('comb', 'healthy', 'outer', 'ball', 'inner')
SETTINGS = {(s, b) for s in (1200, 1500, 1800) for b in (0, 25, 50)}
BASELINES = ('CNN-BiLSTM', 'MSIFNM', 'ResNet', 'AlexNet', 'DRHRML')
VARIANTS = ('T-A-MLP', 'T-MLP', 'A-MLP', 'MLP', 'T-A-MLP-random', 'time-freq', 'time-tf', 'freq-tf')


def config(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    for key in ('self_root', 'paderborn_root', 'mapping', 'output', 'cache'):
        p = Path(cfg[key])
        cfg[key] = p if p.is_absolute() else ROOT / p
    return cfg


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def slug(name):
    return name.replace(' ', '_').replace('/', '_')
