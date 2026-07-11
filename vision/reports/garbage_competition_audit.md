# ModelScope Garbage Competition Subset Audit

- Generated: 2026-07-10T19:45:07
- Dataset: `swift/garbage_competition` (train only)
- Manifest rows: 3840
- Files match manifest: True
- Pillow/quality-review findings: 11
- Blocking unreadable images: 0
- Manual quality-review candidates: 11
- Exact duplicate groups: 0
- Empty class present: False
- Max/min class ratio: 1.0
- Suitable as train source: True

| Target class | Images |
| --- | ---: |
| recyclable | 960 |
| hazardous | 960 |
| kitchen | 960 |
| other | 960 |

## Manual Review Required

The download uses the dataset's official `label_name` large-class prefix. Automatic checks cannot prove that every image is correctly labelled or visually relevant. Review the four sample grids and the low-sharpness candidates before using this source for training.

## Label Coverage

### recyclable

Official subclass labels represented: 136

### hazardous

Official subclass labels represented: 14

### kitchen

Official subclass labels represented: 51

### other

Official subclass labels represented: 50

