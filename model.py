"""Networks and the two rollout strategies that share one step function.

Design
------
The whole codebase runs on a single canonical tensor shape ``(case, time, feature)``
in which the *first ``n_ar`` feature columns are the autoregressive state channels*
(e.g. M) and the rest are forcings. Given that convention:

* ``_step`` is the one forward pass shared by both predictors. ``predict_tendency``
  is a residual flag on that step (the net predicts an increment that is added to
  the previous state) -- meaningful in both modes, so state-vs-tendency is no
  longer a data-layout decision.
* ``ParallelPredictor`` is *teacher forcing*: every sample is independent and the
  true previous state is fed in. It operates on flattened ``(sample, feature)``.
* ``AutoregressivePredictor`` is a *rollout*: the predicted state is fed back.
  It operates on ``(case, time, feature)``, trains on k-step windows and tests on
  the full free rollout.
"""
import math
import statistics
import time
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
class LinearRegression(nn.Module):
    def __init__(self, input_size=1, output_size=1):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.linear(x)


class FCNN(nn.Module):
    """Fully-connected net with independent hidden layers.

    This is the corrected architecture: one distinct ``nn.Linear`` per hidden
    layer (the old ``FCNN`` reused a single hidden module, so its hidden layers
    shared weights -- that was the bug behind the FCNN vs FCNN_corrected re-runs).
    """

    def __init__(self, input_size=1, n_neurons_list=(16, 16, 16),
                 activation=nn.ReLU(), output_size=1):
        super().__init__()
        n_neurons_list = list(n_neurons_list)
        layers = [nn.Linear(input_size, n_neurons_list[0]), activation]
        for a, b in zip(n_neurons_list[:-1], n_neurons_list[1:]):
            layers += [nn.Linear(a, b), activation]
        layers.append(nn.Linear(n_neurons_list[-1], output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}


def build_activation(name):
    try:
        return ACTIVATIONS[name]()
    except KeyError:
        raise ValueError(f"Unknown activation {name!r}; choose from {sorted(ACTIVATIONS)}.") from None


def build_loss(name):
    """Loss function named as in torch.nn.functional, e.g. "mse_loss" or "l1_loss".

    Called as loss(pred, target) with the default mean reduction, like nn.MSELoss().
    """
    fn = getattr(F, name, None) if isinstance(name, str) else None
    if fn is None or not callable(fn) or not name.endswith("_loss"):
        raise ValueError(f"Unknown loss {name!r}: give the name of a torch.nn.functional "
                         f"loss, e.g. 'mse_loss'.")
    return fn


# --------------------------------------------------------------------------- #
# Shared step + rollout
# --------------------------------------------------------------------------- #
def _step(network, x, n_ar, predict_tendency):
    """One forward pass. x is (batch, n_ar + n_forcings); returns (batch, n_ar).

    With predict_tendency the network output is an increment added to the current
    state channels x[:, :n_ar]; otherwise it is the next state directly.
    """
    out = network(x)
    if not predict_tendency:
        return out
    if n_ar != out.shape[-1]:
        raise ValueError(
            f"predict_tendency needs one state channel per output "
            f"(n_ar={n_ar}, output width={out.shape[-1]}): the residual is added to "
            f"x[:, :n_ar]. Put the previous-state variable(s) in ar_features, or use "
            f"FeatureSelector(target_tendency=True) to train on dM directly."
        )
    return x[:, :n_ar] + out


def rollout(network, seq, n_ar=1, predict_tendency=False):
    """Free autoregressive rollout.

    seq: (batch, seq_len, n_ar + n_forcings). The state channels of seq[:, 0] seed
    the rollout; forcings are read from seq at each step and predicted states are
    fed back. Returns predicted states (batch, seq_len, n_ar).
    """
    seq_len = seq.shape[1]
    x = seq[:, 0, :]
    preds = []
    for t in range(seq_len):
        y = _step(network, x, n_ar, predict_tendency)
        preds.append(y)
        if t + 1 < seq_len:
            x = torch.cat([y, seq[:, t + 1, n_ar:]], dim=-1)
    return torch.stack(preds, dim=1)


# --------------------------------------------------------------------------- #
# Early stopping
# --------------------------------------------------------------------------- #
def _state_copy(network):
    return {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}


class EarlyStopping:
    """Stop when the smoothed test loss has not improved for ``patience`` epochs.

    Each epoch the test loss is smoothed by the median of the last ``window``
    epochs (robust to isolated spikes in a noisy tail). A new smoothed best must
    beat the previous best by ``min_delta`` in log10 units, i.e. by a relative
    amount (0.005 is about 1.2 %), so one threshold works at any loss magnitude.
    No stop is decided before ``min_epochs``, so an early plateau (common with
    tanh networks before the loss drops) is not mistaken for convergence.

    The kept weights are those of the *raw* test-loss minimum (``best_state``):
    the smoothed minimum is an average over a window and belongs to no single
    set of weights. ``stop_reason`` records why training stopped:

    * "increase"  - the smoothed loss now sits more than min_delta above its best;
    * "plateau"   - it is within min_delta of its best;
    * "nonfinite" - the test loss became NaN or inf.

    ``update`` takes the network optionally so the rule can be tested on plain
    loss sequences.
    """

    def __init__(self, patience=200, min_delta=5e-3, window=25, min_epochs=300):
        if patience < 1 or window < 1 or min_epochs < 0 or min_delta < 0:
            raise ValueError("patience and window must be >= 1; min_epochs and "
                             "min_delta must be >= 0.")
        self.patience = patience
        self.min_delta = min_delta
        self.window = window
        self.min_epochs = min_epochs

        self.train_history, self.test_history = [], []
        self.best_loss = math.inf          # raw test-loss minimum
        self.best_epoch = None
        self.best_state = None
        self.best_log_smooth = math.inf    # best smoothed loss, log10
        self.best_smooth_epoch = None
        self.smoothed = None               # latest smoothed loss (raw units)
        self.stop_reason = None
        self.stopped_epoch = None

    def _stop(self, epoch, reason):
        self.stop_reason, self.stopped_epoch = reason, epoch
        return True

    def update(self, epoch, train_loss, test_loss, network=None):
        """Record one epoch; return True if training should stop."""
        train_loss, test_loss = float(train_loss), float(test_loss)
        self.train_history.append(train_loss)
        self.test_history.append(test_loss)
        if not math.isfinite(test_loss):
            return self._stop(epoch, "nonfinite")

        if test_loss < self.best_loss:
            self.best_loss, self.best_epoch = test_loss, epoch
            if network is not None:
                self.best_state = _state_copy(network)

        if len(self.test_history) < self.window:
            return False
        self.smoothed = statistics.median(self.test_history[-self.window:])
        log_s = math.log10(max(self.smoothed, 1e-300))
        if log_s < self.best_log_smooth - self.min_delta:
            self.best_log_smooth, self.best_smooth_epoch = log_s, epoch

        if epoch < self.min_epochs:
            return False
        if epoch - self.best_smooth_epoch >= self.patience:
            rising = log_s - self.best_log_smooth > self.min_delta
            return self._stop(epoch, "increase" if rising else "plateau")
        return False

    def summary(self):
        return dict(best_epoch=self.best_epoch, best_test_loss=self.best_loss,
                    stopped_epoch=self.stopped_epoch, stop_reason=self.stop_reason)


# --------------------------------------------------------------------------- #
# Predictors
# --------------------------------------------------------------------------- #
class Predictor(ABC):
    def __init__(self, network, criterion, optimizer, device,
                 n_ar=1, predict_tendency=False):
        self.network = network
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.n_ar = n_ar
        self.predict_tendency = predict_tendency

    @abstractmethod
    def train_epoch(self, loader):
        ...

    @abstractmethod
    def test_epoch(self, loader):
        ...

    def fit(self, train_loader, test_loader, n_epochs, early_stopping=None,
            lr_scheduler=None):
        """Train + validate. Yields (epoch, train_losses, test_losses) each epoch.

        early_stopping : an EarlyStopping; training stops when it says so, and once
                         the loop ends the network is reset to its best weights
                         (the final weights are kept in ``self.final_state``).
        lr_scheduler   : e.g. torch.optim.lr_scheduler.ReduceLROnPlateau wrapping
                         this predictor's optimizer. It is stepped with the smoothed
                         test loss when early stopping provides one, else the raw
                         test loss. ``self.lr_trajectory`` records the lr per epoch.
        """
        train_losses, test_losses = [], []
        self.lr_trajectory = []
        self.final_state = None
        start = time.time()
        try:
            for epoch in range(1, n_epochs + 1):
                self.lr_trajectory.append(self.optimizer.param_groups[0]["lr"])
                train_losses.append(self.train_epoch(train_loader))
                test_losses.append(self.test_epoch(test_loader))
                print(f"Epoch {epoch}: train {train_losses[-1]:.3e}; "
                      f"test {test_losses[-1]:.3e}.")
                stop = (early_stopping is not None and
                        early_stopping.update(epoch, train_losses[-1], test_losses[-1],
                                              self.network))
                if lr_scheduler is not None and not stop:
                    smoothed = early_stopping.smoothed if early_stopping is not None else None
                    lr_scheduler.step(smoothed if smoothed is not None else test_losses[-1])
                yield epoch, train_losses, test_losses
                if stop:
                    print(f"Early stopping at epoch {epoch} ({early_stopping.stop_reason}); "
                          f"best epoch {early_stopping.best_epoch}.")
                    break
            # only reached when the loop ends normally, not when the caller breaks out
            if early_stopping is not None and early_stopping.best_state is not None:
                self.final_state = _state_copy(self.network)
                self.network.load_state_dict(early_stopping.best_state)
        finally:
            print(f"Training completed in {int(time.time() - start)} seconds.")


class ParallelPredictor(Predictor):
    """Teacher forcing on flattened (sample, feature) data."""

    def train_epoch(self, loader):
        self.network.to(self.device).train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            pred = _step(self.network, xb, self.n_ar, self.predict_tendency)
            loss = self.criterion(pred, yb)
            total += loss.item()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return total / len(loader)

    def test_epoch(self, loader):
        self.network.eval()
        total = 0.0
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                pred = _step(self.network, xb, self.n_ar, self.predict_tendency)
                total += self.criterion(pred, yb).item()
        return total / len(loader)


class AutoregressivePredictor(Predictor):
    """Rollout on (case, time, feature) data: k-step windows to train, full rollout
    to test."""

    def __init__(self, *args, k=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.k = k

    def _window_loss(self, xw, yw):
        """Mean per-step loss of a free rollout over windows xw (N, L, F), seeded by
        the true state at the first step of each window."""
        length = xw.shape[1]
        x = xw[:, 0, :]
        loss = 0.0
        for j in range(length):
            y = _step(self.network, x, self.n_ar, self.predict_tendency)
            loss = loss + self.criterion(y, yw[:, j, :])
            if j + 1 < length:
                x = torch.cat([y, xw[:, j + 1, self.n_ar:]], dim=-1)
        return loss / length

    def train_epoch(self, loader):
        """Train on k-step windows. When T % k != 0 the remaining tail is one more,
        shorter window; the window and tail losses are weighted by their number of
        steps, so the batch loss is the mean over all T predicted steps."""
        self.network.to(self.device).train()
        total, n_batches = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            B, T, F = xb.shape
            n_win, tail = divmod(T, self.k)
            T_main = n_win * self.k
            loss = 0.0
            if n_win:
                xw = xb[:, :T_main, :].reshape(B * n_win, self.k, F)
                yw = yb[:, :T_main, :].reshape(B * n_win, self.k, yb.shape[-1])
                loss = loss + self._window_loss(xw, yw) * T_main
            if tail:
                loss = loss + self._window_loss(xb[:, T_main:, :], yb[:, T_main:, :]) * tail
            loss = loss / T

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item()
            n_batches += 1
        return total / n_batches

    def test_epoch(self, loader):
        self.network.to(self.device).eval()
        total = 0.0
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                pred = rollout(self.network, xb, self.n_ar, self.predict_tendency)
                total += self.criterion(pred, yb).item()
        return total / len(loader)
