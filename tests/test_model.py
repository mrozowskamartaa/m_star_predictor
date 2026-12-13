import numpy as np
import torch
from torch import nn, optim
import torch.utils.data as Data
import pytest

from model import (
    LinearRegression, FCNN, _step, rollout,
    ParallelPredictor, AutoregressivePredictor,
)


class ConstantNet(nn.Module):
    """Ignores its input and returns a constant vector of length n_ar."""
    def __init__(self, c, n_ar=1):
        super().__init__()
        self.register_buffer("c", torch.full((n_ar,), float(c)))

    def forward(self, x):
        return self.c.expand(x.shape[0], -1)


# --------------------------------------------------------------------------- #
# _step: state vs tendency arithmetic
# --------------------------------------------------------------------------- #
def test_step_state_mode_returns_network_output():
    net = ConstantNet(2.0, n_ar=1)
    x = torch.tensor([[5.0, 9.0], [1.0, 0.0]])   # state channel = col 0
    out = _step(net, x, n_ar=1, predict_tendency=False)
    torch.testing.assert_close(out, torch.tensor([[2.0], [2.0]]))


def test_step_tendency_mode_adds_previous_state():
    net = ConstantNet(2.0, n_ar=1)
    x = torch.tensor([[5.0, 9.0], [1.0, 0.0]])
    out = _step(net, x, n_ar=1, predict_tendency=True)   # prev_state + increment
    torch.testing.assert_close(out, torch.tensor([[7.0], [3.0]]))


# --------------------------------------------------------------------------- #
# rollout: feedback correctness (closed-form)
# --------------------------------------------------------------------------- #
def test_rollout_constant_tendency_accumulates():
    # predict_tendency=True with constant increment c -> state_t = init + (t+1)*c
    c, init, T = 0.5, 3.0, 5
    net = ConstantNet(c, n_ar=1)
    seq = torch.zeros(2, T, 3)          # F = 1 state + 2 forcings
    seq[:, 0, 0] = init
    out = rollout(net, seq, n_ar=1, predict_tendency=True)
    expected = init + c * torch.arange(1, T + 1).float()
    torch.testing.assert_close(out[0, :, 0], expected)
    torch.testing.assert_close(out[1, :, 0], expected)


def test_rollout_state_mode_is_constant():
    # predict_tendency=False with constant net -> every step equals c
    net = ConstantNet(7.0, n_ar=1)
    seq = torch.randn(3, 4, 2)
    out = rollout(net, seq, n_ar=1, predict_tendency=False)
    torch.testing.assert_close(out, torch.full((3, 4, 1), 7.0))


def test_rollout_shape_multi_ar():
    net = ConstantNet(1.0, n_ar=2)
    seq = torch.randn(6, 8, 5)          # F = 2 state + 3 forcings
    out = rollout(net, seq, n_ar=2, predict_tendency=False)
    assert out.shape == (6, 8, 2)


def test_rollout_feeds_prediction_not_truth():
    # a net that reads its own state channel: out = state + 1 (tendency=False).
    class Increment(nn.Module):
        def forward(self, x):
            return x[:, :1] + 1.0
    net = Increment()
    seq = torch.zeros(1, 3, 1)          # only a state channel, init 0
    out = rollout(net, seq, n_ar=1, predict_tendency=False)
    # fed back: 0 -> 1 -> 2 -> 3
    torch.testing.assert_close(out[0, :, 0], torch.tensor([1.0, 2.0, 3.0]))


# --------------------------------------------------------------------------- #
# FCNN architecture: hidden layers are independent (the bug fix)
# --------------------------------------------------------------------------- #
def test_fcnn_hidden_layers_are_distinct():
    net = FCNN(input_size=3, n_neurons_list=[4, 4, 4])
    linears = [m for m in net.network if isinstance(m, nn.Linear)]
    # input + 2 hidden transitions + output = 4 Linear layers, all distinct objects
    assert len(linears) == 4
    assert len({id(m) for m in linears}) == 4


def test_fcnn_forward_shape():
    net = FCNN(input_size=3, n_neurons_list=[8, 8])
    assert net(torch.randn(10, 3)).shape == (10, 1)


# --------------------------------------------------------------------------- #
# Predictors actually learn (smoke tests for wiring)
# --------------------------------------------------------------------------- #
def test_parallel_predictor_reduces_loss():
    torch.manual_seed(0)
    N = 512
    x = torch.randn(N, 3)
    y = (x @ torch.tensor([[1.0], [-2.0], [0.5]]) + 0.3)   # linear target
    loader = Data.DataLoader(Data.TensorDataset(x, y), batch_size=64, shuffle=True)

    net = LinearRegression(input_size=3)
    pred = ParallelPredictor(net, nn.MSELoss(), optim.Adam(net.parameters(), lr=0.05),
                             device="cpu", n_ar=1, predict_tendency=False)
    losses = [t for _, t, _ in pred.fit(loader, loader, n_epochs=40)]
    assert losses[-1][-1] < losses[0][0] * 0.1


def test_autoregressive_predictor_reduces_loss():
    # synthetic dynamical system: M[t+1] = M[t] + 0.5*forcing[t]  (a tendency model)
    torch.manual_seed(0)
    n_cases, T = 32, 24
    forcing = torch.randn(n_cases, T, 1) * 0.1
    M = torch.zeros(n_cases, T, 1)
    for t in range(1, T):
        M[:, t] = M[:, t - 1] + 0.5 * forcing[:, t - 1]
    # canonical (case, time, feature): col 0 = state M, col 1 = forcing
    X = torch.cat([M, forcing], dim=-1)
    Y = M                                     # target is the state sequence
    loader = Data.DataLoader(Data.TensorDataset(X, Y), batch_size=8, shuffle=True)

    net = FCNN(input_size=2, n_neurons_list=[16, 16], activation=nn.Tanh())
    pred = AutoregressivePredictor(net, nn.MSELoss(),
                                   optim.Adam(net.parameters(), lr=1e-2),
                                   device="cpu", n_ar=1, predict_tendency=True, k=4)
    losses = [t for _, t, _ in pred.fit(loader, loader, n_epochs=60)]
    assert losses[-1][-1] < losses[0][0]


def test_parallel_and_ar_share_step_for_seq_len_one():
    # a single-timestep rollout must equal one parallel _step (same net, same math)
    torch.manual_seed(1)
    net = FCNN(input_size=4, n_neurons_list=[8])
    x = torch.randn(5, 4)
    parallel_out = _step(net, x, n_ar=1, predict_tendency=True)
    ar_out = rollout(net, x.unsqueeze(1), n_ar=1, predict_tendency=True)[:, 0, :]
    torch.testing.assert_close(parallel_out, ar_out)


# --------------------------------------------------------------------------- #
# Autoregressive tail (T % k != 0)
# --------------------------------------------------------------------------- #
class _CountingMSE(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_calls = 0

    def forward(self, pred, y):
        self.n_calls += 1
        return ((pred - y) ** 2).mean()


@pytest.mark.parametrize("T,k", [(8, 4), (10, 4), (3, 4)])
def test_ar_train_epoch_scores_every_step(T, k):
    torch.manual_seed(0)
    X, y = torch.randn(2, T, 3), torch.randn(2, T, 1)
    loader = Data.DataLoader(Data.TensorDataset(X, y), batch_size=2)
    net = nn.Linear(3, 1)
    crit = _CountingMSE()
    pred = AutoregressivePredictor(net, crit, optim.SGD(net.parameters(), lr=0.0), "cpu",
                                   n_ar=1, k=k)
    loss = pred.train_epoch(loader)
    n_win, tail = divmod(T, k)
    assert crit.n_calls == (k if n_win else 0) + tail     # one call per step of each window
    assert np.isfinite(loss)


def test_ar_tail_loss_is_mean_over_all_steps():
    # with a frozen net the loss must equal the per-step mean over all T steps of the
    # rollouts (windows of k, then the tail), each seeded with the true state
    torch.manual_seed(0)
    T, k = 7, 3
    X, y = torch.randn(1, T, 2), torch.randn(1, T, 1)
    net = nn.Linear(2, 1)
    pred = AutoregressivePredictor(net, nn.MSELoss(), optim.SGD(net.parameters(), lr=0.0),
                                   "cpu", n_ar=1, k=k)
    loss = pred.train_epoch(Data.DataLoader(Data.TensorDataset(X, y), batch_size=1))
    with torch.no_grad():
        errs = []
        for s, e in [(0, 3), (3, 6), (6, 7)]:
            out = rollout(net, X[:, s:e], n_ar=1)
            errs += [((out[:, j] - y[:, s + j]) ** 2).mean().item() for j in range(e - s)]
    assert loss == pytest.approx(np.mean(errs), rel=1e-5)


# --------------------------------------------------------------------------- #
# Loss / activation factories
# --------------------------------------------------------------------------- #
def test_build_loss_uses_functional_names():
    from model import build_loss
    a, b = torch.tensor([0.0, 2.0]), torch.tensor([1.0, 0.0])
    assert build_loss("mse_loss")(a, b).item() == pytest.approx(2.5)
    assert build_loss("l1_loss")(a, b).item() == pytest.approx(1.5)
    for bad in ("relu", "not_a_loss", None):
        with pytest.raises(ValueError):
            build_loss(bad)


def test_build_activation():
    from model import build_activation
    assert isinstance(build_activation("tanh"), nn.Tanh)
    with pytest.raises(ValueError):
        build_activation("swish")


# --------------------------------------------------------------------------- #
# Early stopping on synthetic loss sequences
# --------------------------------------------------------------------------- #
def _feed(stopper, test_losses, train_losses=None):
    for e, te in enumerate(test_losses, start=1):
        tr = train_losses[e - 1] if train_losses is not None else te
        if stopper.update(e, tr, te):
            return e
    return None


def test_early_stopping_never_stops_on_steady_decrease():
    from model import EarlyStopping
    es = EarlyStopping(patience=20, window=5, min_epochs=0)
    assert _feed(es, [10 * 0.98 ** e for e in range(500)]) is None
    assert es.stop_reason is None


def test_early_stopping_flags_increase_and_keeps_raw_minimum():
    from model import EarlyStopping
    rng = np.random.default_rng(0)
    e = np.arange(1, 601)
    u = 10 ** (((e - 200) / 200.0) ** 2 - 2)                 # U-shape, minimum at 200
    noisy = u * (1 + 0.05 * rng.standard_normal(len(e)))
    es = EarlyStopping(patience=100, window=15, min_epochs=50)
    stopped = _feed(es, noisy)
    assert stopped is not None and es.stop_reason == "increase"
    assert abs(es.best_epoch - 200) < 30
    assert es.best_loss == pytest.approx(noisy[:stopped].min())


def test_early_stopping_flags_plateau_despite_spikes():
    from model import EarlyStopping
    rng = np.random.default_rng(1)
    losses = list(np.geomspace(1.0, 0.01, 100)) + [0.01] * 400
    losses = [l * (1 + 0.01 * rng.standard_normal()) for l in losses]
    for i in range(120, 500, 37):                             # isolated spikes
        losses[i] *= 20
    es = EarlyStopping(patience=80, window=9, min_epochs=0)
    stopped = _feed(es, losses)
    assert es.stop_reason == "plateau"
    assert 150 < stopped < 260


def test_early_stopping_waits_for_min_epochs():
    # a tanh-like early plateau followed by a drop must not stop before min_epochs
    from model import EarlyStopping
    losses = [1.0] * 300 + list(np.geomspace(1.0, 1e-3, 200)) + [1e-3] * 50
    es = EarlyStopping(patience=100, window=5, min_epochs=400)
    stopped = _feed(es, losses)
    assert stopped is None or stopped > 500
    early = EarlyStopping(patience=100, window=5, min_epochs=0)
    assert _feed(early, losses) < 300                          # what min_epochs prevents


def test_early_stopping_stops_on_nonfinite():
    from model import EarlyStopping
    es = EarlyStopping(patience=10, window=3, min_epochs=0)
    assert _feed(es, [1.0, 0.9, float("nan"), 0.8]) == 3
    assert es.stop_reason == "nonfinite"


def test_fit_stops_early_and_restores_best_weights():
    from model import EarlyStopping

    class Trajectory:                                      # scripted test losses
        def __init__(self, losses):
            self.losses = iter(losses)

    losses = [1.0, 0.5, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] + [1.0] * 40
    net = nn.Linear(1, 1)

    class Scripted(ParallelPredictor):
        def train_epoch(self, loader):
            with torch.no_grad():
                self.network.weight.add_(1.0)              # weights change every epoch
            return 0.1

        def test_epoch(self, loader, _it=iter(losses)):
            return next(_it)

    pred = Scripted(net, nn.MSELoss(), optim.SGD(net.parameters(), lr=0.1), "cpu")
    w0 = net.weight.item()
    es = EarlyStopping(patience=4, window=1, min_epochs=0)
    epochs = [e for e, _, _ in pred.fit(None, None, n_epochs=50, early_stopping=es)]
    assert epochs[-1] == es.stopped_epoch < 50
    assert es.best_epoch == 3 and es.stop_reason == "increase"
    assert net.weight.item() == pytest.approx(w0 + 3)          # weights from epoch 3
    assert pred.final_state["weight"].item() == pytest.approx(w0 + epochs[-1])


def test_fit_lr_scheduler_reduces_lr_on_plateau():
    net = nn.Linear(1, 1)

    class Flat(ParallelPredictor):
        def train_epoch(self, loader):
            return 1.0

        def test_epoch(self, loader):
            return 1.0

    opt = optim.Adam(net.parameters(), lr=1e-2)
    pred = Flat(net, nn.MSELoss(), opt, "cpu")
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    for _ in pred.fit(None, None, n_epochs=20, lr_scheduler=sched):
        pass
    assert pred.lr_trajectory[0] == 1e-2
    assert pred.lr_trajectory[-1] < 1e-2
    assert len(pred.lr_trajectory) == 20
