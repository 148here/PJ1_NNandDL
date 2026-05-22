import argparse
import gzip
from pathlib import Path
from struct import unpack

import matplotlib.pyplot as plt
import numpy as np

import mynn as nn


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--max-samples', type=int, default=16)
    return parser.parse_args()


def load_mnist_images(path, flatten=False):
    with gzip.open(path, 'rb') as f:
        _, num, rows, cols = unpack('>4I', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).astype(np.float32)
    raw_images = images.reshape(num, rows, cols) / 255.0
    if flatten:
        images = raw_images.reshape(num, rows * cols)
    else:
        images = raw_images.reshape(num, 1, rows, cols)
    return images, raw_images


def load_mnist_labels(path):
    with gzip.open(path, 'rb') as f:
        _, num = unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels[:num]


def predict(model, images, batch_size):
    logits_list = []
    for start in range(0, images.shape[0], batch_size):
        logits_list.append(model(images[start:start + batch_size]))
    logits = np.concatenate(logits_list, axis=0)
    preds = np.argmax(logits, axis=1)
    return preds


def save_confusion_matrix(matrix, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap='Blues')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_misclassified(images, labels, preds, save_path, max_samples):
    wrong_idx = np.where(labels != preds)[0][:max_samples]
    cols = 4
    rows = max(1, int(np.ceil(len(wrong_idx) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis('off')
    for ax, idx in zip(axes, wrong_idx):
        ax.imshow(images[idx], cmap='gray')
        ax.set_title(f't:{labels[idx]} p:{preds[idx]}', fontsize=8)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_mlp_weights(model, save_path, max_samples):
    weights = model.layers[0].params['W'].T[:max_samples]
    cols = 4
    rows = max(1, int(np.ceil(weights.shape[0] / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis('off')
    for ax, weight in zip(axes, weights):
        ax.imshow(weight.reshape(28, 28), cmap='coolwarm')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_conv_kernels(model, save_path):
    kernels = model.conv1.params['W'][:, 0]
    cols = 4
    rows = max(1, int(np.ceil(kernels.shape[0] / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis('off')
    for ax, kernel in zip(axes, kernels):
        ax.imshow(kernel, cmap='coolwarm')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    model = nn.models.load_model(args.model_path)
    flatten = isinstance(model, nn.models.Model_MLP)
    data_dir = Path('dataset') / 'MNIST'
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.model_path).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    images, raw_images = load_mnist_images(data_dir / 't10k-images-idx3-ubyte.gz', flatten=flatten)
    labels = load_mnist_labels(data_dir / 't10k-labels-idx1-ubyte.gz')
    preds = predict(model, images, args.batch_size)

    confusion = np.zeros((10, 10), dtype=np.int64)
    for truth, pred in zip(labels, preds):
        confusion[truth, pred] += 1

    save_confusion_matrix(confusion, output_dir / 'confusion_matrix.png')
    save_misclassified(raw_images, labels, preds, output_dir / 'misclassified_examples.png', args.max_samples)

    if isinstance(model, nn.models.Model_MLP):
        save_mlp_weights(model, output_dir / 'mlp_weights.png', args.max_samples)
    else:
        save_conv_kernels(model, output_dir / 'conv_kernels.png')

    accuracy = (preds == labels).mean()
    print(f'accuracy: {accuracy:.6f}')
    print(f'output_dir: {output_dir}')


if __name__ == '__main__':
    main()
