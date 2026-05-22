import numpy as np
import os

class RunnerM():
    """
    This is an exmaple to train, evaluate, save, load the model. However, some of the function calling may not be correct 
    due to the different implementation of those models.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []

    def train(self, train_set, dev_set, **kwargs):
        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        save_dir = kwargs.get("save_dir", "best_model")
        eval_every_epoch = kwargs.get("eval_every_epoch", True)

        os.makedirs(save_dir, exist_ok=True)

        best_score = 0
        global_step = 0

        for epoch in range(num_epochs):
            X, y = train_set

            assert X.shape[0] == y.shape[0]

            idx = np.random.permutation(range(X.shape[0]))

            X = X[idx]
            y = y[idx]

            for iteration in range(0, X.shape[0], self.batch_size):
                train_X = X[iteration : iteration + self.batch_size]
                train_y = y[iteration : iteration + self.batch_size]
                if train_X.shape[0] == 0:
                    continue

                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                trn_score = self.metric(logits, train_y)

                # the loss_fn layer will propagate the gradients.
                self.loss_fn.backward()

                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                global_step += 1
                should_eval = (global_step % log_iters == 0)
                is_last_batch = iteration + self.batch_size >= X.shape[0]
                if eval_every_epoch and is_last_batch:
                    should_eval = True

                if should_eval:
                    dev_score, dev_loss = self.evaluate(dev_set)
                    self.train_loss.append(trn_loss)
                    self.train_scores.append(trn_score)
                    self.dev_scores.append(dev_score)
                    self.dev_loss.append(dev_loss)
                    print(f"epoch: {epoch}, iteration: {iteration}")
                    print(f"[Train] loss: {trn_loss}, score: {trn_score}")
                    print(f"[Dev] loss: {dev_loss}, score: {dev_score}")
                    if dev_score > best_score:
                        save_path = os.path.join(save_dir, 'best_model.pickle')
                        self.save_model(save_path)
                        print(f"best accuracy performence has been updated: {best_score:.5f} --> {dev_score:.5f}")
                        best_score = dev_score

        self.best_score = best_score

    def evaluate(self, data_set):
        X, y = data_set
        total_loss = 0.0
        total_correct = 0.0
        total_size = 0

        for start in range(0, X.shape[0], self.batch_size):
            batch_X = X[start:start + self.batch_size]
            batch_y = y[start:start + self.batch_size]
            if batch_X.shape[0] == 0:
                continue
            logits = self.model(batch_X)
            loss = self.loss_fn(logits, batch_y)
            score = self.metric(logits, batch_y)
            batch_size = batch_X.shape[0]
            total_loss += loss * batch_size
            total_correct += score * batch_size
            total_size += batch_size

        return total_correct / total_size, total_loss / total_size
    
    def save_model(self, save_path):
        self.model.save_model(save_path)
