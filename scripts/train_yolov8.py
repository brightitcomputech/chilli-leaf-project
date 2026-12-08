import argparse, os
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='dataset')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--imgsz', type=int, default=224)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--model', default='yolov8n-cls.pt')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--name', default='chilli_yolov8')
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--patience', type=int, default=15, help='early-stopping patience (epochs with no val improvement)')
    p.add_argument('--optimizer', default='auto', choices=['auto', 'SGD', 'Adam', 'AdamW', 'RMSProp'])
    p.add_argument('--lr0', type=float, default=0.01, help='initial learning rate')
    p.add_argument('--lrf', type=float, default=0.01, help='final LR fraction (cosine schedule target = lr0 * lrf)')
    p.add_argument('--cos-lr', action='store_true', help='use cosine LR scheduler instead of linear decay')
    p.add_argument('--label-smoothing', type=float, default=0.0, help='e.g. 0.1 to soften one-hot labels')
    p.add_argument('--dropout', type=float, default=0.0, help='classification head dropout, e.g. 0.2')
    p.add_argument('--resume', action='store_true', help='resume the last interrupted run for --name')
    p.add_argument('--freeze', type=int, default=0, help='freeze the first N layers (fine-tune only the head)')
    # Data augmentation knobs (Ultralytics classify trainer applies these automatically)
    p.add_argument('--degrees', type=float, default=0.0, help='random rotation (deg)')
    p.add_argument('--fliplr', type=float, default=0.5, help='horizontal flip probability')
    p.add_argument('--flipud', type=float, default=0.0, help='vertical flip probability')
    p.add_argument('--hsv-h', type=float, default=0.015)
    p.add_argument('--hsv-s', type=float, default=0.4)
    p.add_argument('--hsv-v', type=float, default=0.4)
    p.add_argument('--erasing', type=float, default=0.4, help='random erasing probability (helps against overfitting on small datasets)')
    a = p.parse_args()

    if not os.path.isdir(os.path.join(a.data, 'train')):
        raise SystemExit('Expected dataset/train/<class> folders. Run prepare_dataset.py first.')

    model = YOLO(a.model)
    project = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'runs', 'classify'))
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
        device=a.device, project=project, name=a.name, patience=a.patience, plots=True,
        cache=False, cls_remap=False, seed=a.seed, resume=a.resume,
        optimizer=a.optimizer, lr0=a.lr0, lrf=a.lrf, cos_lr=a.cos_lr,
        label_smoothing=a.label_smoothing, dropout=a.dropout, freeze=(a.freeze or None),
        degrees=a.degrees, fliplr=a.fliplr, flipud=a.flipud,
        hsv_h=a.hsv_h, hsv_s=a.hsv_s, hsv_v=a.hsv_v, erasing=a.erasing,
    )
    print(f'Best weights: {os.path.join(project, a.name, "weights", "best.pt")}')

if __name__ == '__main__':
    main()
