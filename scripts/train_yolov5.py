import argparse, subprocess, sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default='external/yolov5')
    p.add_argument('--data', default='dataset')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--img', type=int, default=224)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--model', default='yolov5n-cls.pt')
    p.add_argument('--name', default='chilli_yolov5')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--optimizer', default='Adam', choices=['SGD', 'Adam', 'AdamW', 'RMSProp'])
    p.add_argument('--lr0', type=float, default=0.001, help='initial learning rate')
    p.add_argument('--decay', type=float, default=5e-5, help='weight decay')
    p.add_argument('--label-smoothing', type=float, default=0.0, help='e.g. 0.1 for small/noisy datasets')
    p.add_argument('--dropout', type=float, default=None, help='classifier dropout, e.g. 0.3')
    p.add_argument('--cache', default=None, choices=[None, 'ram', 'disk'], help='cache images for faster CPU epochs if RAM/disk allows')
    p.add_argument('--pretrained', action='store_true', default=True, help='start from pretrained ImageNet weights (recommended for a small dataset)')
    p.add_argument('--no-pretrained', dest='pretrained', action='store_false')
    p.add_argument('--resume', action='store_true', help='resume the most recent interrupted run')
    a = p.parse_args()
    repo = Path(a.repo).resolve()
    trainer = repo / 'classify' / 'train.py'
    if not trainer.exists():
        raise SystemExit(f'YOLOv5 classify trainer not found: {trainer}. Clone https://github.com/ultralytics/yolov5')

    cmd = [
        sys.executable, str(trainer),
        '--model', a.model, '--data', str(Path(a.data).resolve()),
        '--epochs', str(a.epochs), '--img', str(a.img), '--batch-size', str(a.batch),
        '--workers', str(a.workers), '--device', 'cpu', '--name', a.name,
        '--seed', str(a.seed), '--optimizer', a.optimizer,
        '--lr0', str(a.lr0), '--decay', str(a.decay),
        '--label-smoothing', str(a.label_smoothing),
    ]
    if a.dropout is not None:
        cmd += ['--dropout', str(a.dropout)]
    if a.cache:
        cmd += ['--cache', a.cache]
    if a.pretrained:
        cmd += ['--pretrained']
    if a.resume:
        cmd += ['--resume']

    print('Running:', ' '.join(cmd))
    subprocess.run(cmd, cwd=repo, check=True)


if __name__ == '__main__':
    main()
