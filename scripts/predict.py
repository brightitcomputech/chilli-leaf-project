import argparse
import time

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()

    model = YOLO(a.weights)

    # Warm-up run: the first call pays a one-off model/graph-load cost that a
    # real deployment would not repeat, so time only the second call.
    model.predict(source=a.image, device=a.device, verbose=False)

    start = time.perf_counter()
    result = model.predict(source=a.image, device=a.device, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    probs = result.probs
    if probs is None:
        raise SystemExit('The supplied weights do not appear to be a YOLO classification model.')

    idx = int(probs.top1)
    name = result.names[idx]
    conf = float(probs.top1conf)

    print(f'Prediction: {name}')
    print(f'Confidence: {conf:.4f} ({conf * 100:.2f}%)')
    print(f'Inference time: {elapsed_ms:.1f} ms ({a.device})')
    print('Top 5:')
    for i in probs.top5:
        print(f'  {result.names[int(i)]}: {float(probs.data[int(i)]):.4f}')


if __name__ == '__main__':
    main()
