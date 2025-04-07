import torch
import os


class SaveCallback:
    def __init__(self, checkpoint_path, checkpoint_name):
        self.checkpoint_path = checkpoint_path
        self.checkpoint_name = checkpoint_name

    def on_epoch_end(self, trainer, **kwargs):
        os.makedirs(self.checkpoint_path, exist_ok=True)
        checkpoint = {
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
        }
        torch.save(checkpoint, os.path.join(self.checkpoint_path, self.checkpoint_name))


class SaveBestCallback(SaveCallback):
    def __init__(self, checkpoint_path, checkpoint_name, monitor="loss"):
        super().__init__(checkpoint_path, checkpoint_name)
        self.monitor = monitor
        self.best = float("inf") if "loss" in monitor else -float("inf")

    def on_epoch_end(self, trainer, **kwargs):
        current = kwargs.get(self.monitor)
        if current is None:
            return
        if ("loss" in self.monitor and current < self.best) or (
            "acc" in self.monitor and current > self.best
        ):
            self.best = current
            os.makedirs(self.checkpoint_path, exist_ok=True)
            checkpoint = {
                "model_state_dict": trainer.model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "epoch": trainer.epoch,
                "best": self.best,
            }
            torch.save(
                checkpoint, os.path.join(self.checkpoint_path, self.checkpoint_name)
            )


class SaveLastCallback(SaveCallback):
    def __init__(self, checkpoint_path, checkpoint_name):
        super().__init__(checkpoint_path, checkpoint_name)

    def on_epoch_end(self, trainer, **kwargs):
        os.makedirs(self.checkpoint_path, exist_ok=True)
        checkpoint = {
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "epoch": trainer.epoch,
        }
        torch.save(checkpoint, os.path.join(self.checkpoint_path, self.checkpoint_name))


class EarlyStoppingCallback:
    def __init__(self, monitor="val_loss", patience=5):
        self.monitor = monitor
        self.patience = patience
        self.best = float("inf") if "loss" in monitor else -float("inf")
        self.counter = 0
        self.stop = False

    def on_epoch_end(self, trainer, **kwargs):
        current = kwargs.get(self.monitor)
        if current is None:
            return
        if ("loss" in self.monitor and current < self.best) or (
            "acc" in self.monitor and current > self.best
        ):
            self.best = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
