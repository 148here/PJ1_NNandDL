import argparse
import gzip
from pathlib import Path
from struct import unpack

import numpy as np

import mynn as nn


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--split', choices=['test', 'train'], default='test')
    parser.add_argument('--batch-size', type=int, default=128)
    return parser.parse_args()


def load_mnist_images(path, flatten=False):
    with gzip.open(path, 'rb') as f:
        _, num, rows, cols = unpack('>4I', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).astype(np.float32)
    if flatten:
        images = images.reshape(num, rows * cols)
    else:
        images = images.reshape(num, 1, rows, cols)
    return images / 255.0


def load_mnist_labels(path):
    with gzip.open(path, 'rb') as f:
        _, num = unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels[:num]


def evaluate(model, images, labels, batch_size):
    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    total_loss = 0.0
    total_correct = 0.0
    total_size = 0
    for start in range(0, labels.shape[0], batch_size):
        batch_images = images[start:start + batch_size]
        batch_labels = labels[start:start + batch_size]
        logits = model(batch_images)
        loss = loss_fn(logits, batch_labels)
        acc = nn.metric.accuracy(logits, batch_labels)
        total_loss += loss * batch_labels.shape[0]
        total_correct += acc * batch_labels.shape[0]
        total_size += batch_labels.shape[0]
    return total_correct / total_size, total_loss / total_size


def main():
    args = parse_args()
    model = nn.models.load_model(args.model_path)
    flatten = isinstance(model, nn.models.Model_MLP)
    data_dir = Path('dataset') / 'MNIST'

    if args.split == 'train':
        image_path = data_dir / 'train-images-idx3-ubyte.gz'
        label_path = data_dir / 'train-labels-idx1-ubyte.gz'
    else:
        image_path = data_dir / 't10k-images-idx3-ubyte.gz'
        label_path = data_dir / 't10k-labels-idx1-ubyte.gz'

    images = load_mnist_images(image_path, flatten=flatten)
    labels = load_mnist_labels(label_path)
    acc, loss = evaluate(model, images, labels, args.batch_size)
    print(f'accuracy: {acc:.6f}')
    print(f'loss: {loss:.6f}')


if __name__ == '__main__':
    main()
