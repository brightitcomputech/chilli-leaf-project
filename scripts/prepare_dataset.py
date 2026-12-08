import argparse, json, random, shutil
from pathlib import Path
from collections import defaultdict
from PIL import Image

EXTS={'.jpg','.jpeg','.png','.bmp','.webp'}

def main():
    p=argparse.ArgumentParser(description='Split class-folder images into train/val/test.')
    p.add_argument('--source',default='dataset_raw')
    p.add_argument('--output',default='dataset')
    p.add_argument('--classes',default='configs/classes.json')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--train',type=float,default=.70)
    p.add_argument('--val',type=float,default=.20)
    a=p.parse_args()
    if a.train<=0 or a.val<=0 or a.train+a.val>=1: raise SystemExit('train and val must be >0 and sum to <1')
    source,out=Path(a.source),Path(a.output)
    classes=json.loads(Path(a.classes).read_text(encoding='utf-8'))
    if not source.is_dir(): raise SystemExit(f'Source folder not found: {source.resolve()}')
    missing=[c for c in classes if not (source/c).is_dir()]
    if missing: raise SystemExit('Missing class folders: '+', '.join(missing))
    random.seed(a.seed)
    if out.exists():
        print(f'Output exists: {out.resolve()} (existing files will be overwritten per split/class)')
    counts=defaultdict(int)
    for split in ('train','val','test'):
        for c in classes: (out/split/c).mkdir(parents=True,exist_ok=True)
    for c in classes:
        imgs=[x for x in (source/c).rglob('*') if x.is_file() and x.suffix.lower() in EXTS]
        random.shuffle(imgs)
        n=len(imgs)
        if n<3: print(f'WARNING: {c} has only {n} images; evaluation will be weak.')
        n_train=max(1,int(n*a.train)) if n else 0
        n_val=max(1,int(n*a.val)) if n-n_train>=2 else max(0,n-n_train-1)
        if n_train+n_val>n: n_val=max(0,n-n_train)
        parts={'train':imgs[:n_train],'val':imgs[n_train:n_train+n_val],'test':imgs[n_train+n_val:]}
        for split,items in parts.items():
            for i,src in enumerate(items):
                try:
                    with Image.open(src) as im: im.verify()
                    dest=out/split/c/f'{src.stem}_{i:06d}{src.suffix.lower()}'
                    shutil.copy2(src,dest); counts[(split,c)]+=1
                except Exception as e: print(f'SKIP unreadable {src}: {e}')
    print('\nDataset split summary')
    for split in ('train','val','test'):
        total=sum(counts[(split,c)] for c in classes)
        print(f'{split}: {total}')
        for c in classes: print(f'  {c}: {counts[(split,c)]}')
    print(f'\nDone: {out.resolve()}')
if __name__=='__main__': main()
