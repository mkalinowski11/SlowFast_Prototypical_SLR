import torch
import os
import matplotlib.pyplot as plt
import pandas as pd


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


class SaveMetricsCallback:
    def __init__(self, save_dir, fig_name, save_metrics=True):
        self.save_dir = save_dir
        self.fig_name = fig_name
        self.loss_history = []
        self.acc_history = []
        self.save_metrics = save_metrics
        os.makedirs(self.save_dir, exist_ok=True)

    def on_epoch_end(self, trainer, loss, acc, **kwargs):
        if loss is not None:
            self.loss_history.append(loss)
        if acc is not None:
            self.acc_history.append(acc)

        if self.loss_history and self.acc_history:
            fig, ax1 = plt.subplots()
            ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

            ax1.plot(
                range(1, len(self.loss_history) + 1),
                self.loss_history,
                label="Loss",
                color="tab:red",
            )
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Loss", color="tab:red")
            ax1.tick_params(axis="y", labelcolor="tab:red")

            ax2 = ax1.twinx()
            ax2.plot(
                range(1, len(self.acc_history) + 1),
                self.acc_history,
                label="Accuracy",
                color="tab:blue",
            )
            ax2.set_ylabel("Accuracy", color="tab:blue")
            ax2.tick_params(axis="y", labelcolor="tab:blue")

            fig.tight_layout()
            plt.savefig(os.path.join(self.save_dir, self.fig_name))
            plt.close(fig)
            if self.save_metrics:
                data = {"loss": self.loss_history, "accuracy": self.acc_history}
                df = pd.DataFrame(data)
                df.to_csv(os.path.join(self.save_dir, "metrics.csv"))
