import argparse
import gzip
import json
import pickle
from pathlib import Path
from struct import unpack

import matplotlib.pyplot as plt
import numpy as np

import mynn as nn
from draw_tools.plot import plot


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
    parser.add_argument('--optimizer', choices=['sgd', 'momentum'], default='sgd')
    parser.add_argument('--scheduler', choices=['none', 'multistep', 'exp'], default='none')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--valid-size', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=309)
    parser.add_argument('--log-iters', type=int, default=100)
    parser.add_argument('--save-root', type=str, default='outputs')
    parser.add_argument('--exp-name', type=str, default=None)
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


def load_dataset(flatten, valid_size, seed):
    data_dir = Path('dataset') / 'MNIST'
    train_imgs = load_mnist_images(data_dir / 'train-images-idx3-ubyte.gz', flatten=flatten)
    train_labs = load_mnist_labels(data_dir / 'train-labels-idx1-ubyte.gz')
    test_imgs = load_mnist_images(data_dir / 't10k-images-idx3-ubyte.gz', flatten=flatten)
    test_labs = load_mnist_labels(data_dir / 't10k-labels-idx1-ubyte.gz')

    rng = np.random.RandomState(seed)
    idx = rng.permutation(train_labs.shape[0])
    valid_idx = idx[:valid_size]
    train_idx = idx[valid_size:]

    train_set = (train_imgs[train_idx], train_labs[train_idx])
    valid_set = (train_imgs[valid_idx], train_labs[valid_idx])
    test_set = (test_imgs, test_labs)
    return train_set, valid_set, test_set, idx


def build_model(args):
    if args.model == 'mlp':
        model = nn.models.Model_MLP([28 * 28, 256, 10], 'ReLU')
    else:
        model = nn.models.Model_CNN(conv_channels=(8, 16), hidden_dim=128, num_classes=10, input_size=28)

    if args.weight_decay > 0:
        for layer in model.layers:
            if layer.optimizable:
                layer.weight_decay = True
                layer.weight_decay_lambda = args.weight_decay
    return model


def build_optimizer(args, model):
    default_lr = 0.05 if args.model == 'mlp' else 0.02
    lr = args.lr if args.lr is not None else default_lr
    if args.optimizer == 'momentum':
        optimizer = nn.optimizer.MomentGD(init_lr=lr, model=model, mu=args.momentum)
    else:
        optimizer = nn.optimizer.SGD(init_lr=lr, model=model)
    return optimizer, lr


def build_scheduler(args, optimizer, steps_per_epoch):
    if args.scheduler == 'multistep':
        milestones = [steps_per_epoch * 2, steps_per_epoch * 4]
        return nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=milestones, gamma=0.5)
    if args.scheduler == 'exp':
        return nn.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.995)
    return None


def evaluate_model(model, data_set, batch_size):
    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    total_loss = 0.0
    total_correct = 0.0
    total_size = 0
    images, labels = data_set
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
    np.random.seed(args.seed)

    exp_name = args.exp_name or f'{args.model}_{args.optimizer}'
    save_dir = Path(args.save_root) / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)

    flatten = args.model == 'mlp'
    train_set, valid_set, test_set, idx = load_dataset(flatten=flatten, valid_size=args.valid_size, seed=args.seed)

    with open(save_dir / 'split_idx.pickle', 'wb') as f:
        pickle.dump(idx, f)

    model = build_model(args)
    optimizer, lr = build_optimizer(args, model)
    steps_per_epoch = int(np.ceil(train_set[0].shape[0] / args.batch_size))
    scheduler = build_scheduler(args, optimizer, steps_per_epoch)
    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    runner = nn.runner.RunnerM(model, optimizer, nn.metric.accuracy, loss_fn, batch_size=args.batch_size, scheduler=scheduler)

    runner.train(
        train_set,
        valid_set,
        num_epochs=args.epochs,
        log_iters=args.log_iters,
        save_dir=str(save_dir),
        eval_every_epoch=True,
    )

    best_model_path = save_dir / 'best_model.pickle'
    best_model = nn.models.load_model(best_model_path)
    valid_score, valid_loss = evaluate_model(best_model, valid_set, args.batch_size)
    test_score, test_loss = evaluate_model(best_model, test_set, args.batch_size)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot(runner, np.array(axes))
    fig.tight_layout()
    fig.savefig(save_dir / 'learning_curve.png', dpi=200)
    plt.close(fig)

    metrics = {
        'model': args.model,
        'optimizer': args.optimizer,
        'scheduler': args.scheduler,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': lr,
        'weight_decay': args.weight_decay,
        'best_valid_accuracy': float(valid_score),
        'best_valid_loss': float(valid_loss),
        'test_accuracy': float(test_score),
        'test_loss': float(test_loss),
        'history_points': len(runner.train_scores),
    }
    with open(save_dir / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
