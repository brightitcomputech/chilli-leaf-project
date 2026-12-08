import argparse, json
from pathlib import Path
from ultralytics import YOLO

def main():
    p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--data',default='dataset'); p.add_argument('--split',default='test',choices=['val','test']); a=p.parse_args()
    model=YOLO(a.weights); metrics=model.val(data=a.data,split=a.split,device='cpu',plots=True)
    # Ultralytics classification metrics expose top1/top5 accuracy.
    out={'model':'YOLOv8-cls','task':'classification','split':a.split,
         'top1_accuracy':float(getattr(metrics,'top1',0.0)),
         'top5_accuracy':float(getattr(metrics,'top5',0.0))}
    Path('results').mkdir(exist_ok=True); Path('results/metrics_yolov8.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
