import json
from pathlib import Path
files=[Path('results/metrics_yolov5.json'),Path('results/metrics_yolov8.json')]
rows=[]
for f in files:
    if f.exists():
        d=json.loads(f.read_text(encoding='utf-8'))
        if d.get('task')=='classification' and 'top1_accuracy' in d: rows.append((d.get('model',f.stem),float(d['top1_accuracy']),d.get('notes','')))
if not rows:
    print('No classification metrics found. Run evaluate_yolov8.py and create results/metrics_yolov5.json from YOLOv5 classify/val.py Top-1 output.'); raise SystemExit(0)
rows.sort(key=lambda x:x[1],reverse=True)
print('\nCLASSIFICATION COMPARISON (Top-1 accuracy)')
for name,acc,note in rows: print(f'{name:18s} {acc:.4f} ({acc*100:.2f}%) {note}')
print('\nYOLOv7 detection metrics are not comparable with classification Top-1 accuracy.')
