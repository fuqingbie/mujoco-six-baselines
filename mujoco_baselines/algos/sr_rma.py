"""Concurrent QR-SAC with self-supervised history and risk-conditioned actions."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common.running_norm import RunningNorm
from ..envs.perturbed import make_train_env
from .rma import (
    LOG_STD_MAX,
    LOG_STD_MIN,
    HistoryAdapter,
    _action_scale_bias,
    _append_jsonl,
    _atomic_json,
    _current_context,
    _env_rng_state,
    _quantile_huber_loss,
    _restore_env_rng,
    _rng_states,
    _seed_everything,
    _set_rng_states,
)
from .seq_replay import SeqReplay


class HistoryEncoder(HistoryAdapter):
    def __init__(self, length, obs_dim, act_dim, z_dim, bounded):
        super().__init__(length, obs_dim, act_dim)
        if z_dim != self.fc2.out_features:
            self.fc2 = nn.Linear(self.fc2.in_features, z_dim)
        self.bounded = bounded

    def forward(self, history):
        x = F.relu(self.fc1(history)).transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        z = self.fc2(self.flat(x))
        return z.tanh() if self.bounded else F.relu(z)


def _mlp(in_dim, hidden, out_dim, layers):
    modules = []
    for _ in range(layers):
        modules.extend((nn.Linear(in_dim, hidden), nn.ReLU()))
        in_dim = hidden
    modules.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*modules)


class Actor(nn.Module):
    def __init__(self, obs_dim, z_dim, hidden, low, high):
        super().__init__()
        self.net = _mlp(obs_dim + z_dim + 1, hidden, 2 * len(low), layers=3)
        scale, bias = _action_scale_bias(low, high)
        self.register_buffer("action_scale", scale)
        self.register_buffer("action_bias", bias)

    def forward(self, obs, z, beta):
        mean, log_std = self.net(torch.cat((obs, z, beta), dim=-1)).chunk(2, dim=-1)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std.tanh() + 1)
        return mean, log_std

    def sample(self, obs, z, beta):
        mean, log_std = self(obs, z, beta)
        dist = torch.distributions.Normal(mean, log_std.exp())
        raw = dist.rsample()
        y = raw.tanh()
        action = y * self.action_scale + self.action_bias
        # Same change-of-variables correction as the reference RMA actor.
        correction = (self.action_scale * (1 - y.square()) + 1e-6).log()
        log_pi = (dist.log_prob(raw) - correction).sum(dim=-1, keepdim=True)
        return action, log_pi

    def deterministic(self, obs, z, beta):
        mean, _ = self(obs, z, beta)
        return mean.tanh() * self.action_scale + self.action_bias


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, z_dim, hidden, quantiles):
        super().__init__()
        self.net = _mlp(obs_dim + act_dim + 2 + z_dim + 1, hidden, quantiles, layers=3)

    def forward(self, obs, action, context, z, beta):
        return self.net(torch.cat((obs, action, context, z, beta), dim=-1))


def lower_tail(quantiles, beta, tau):
    """Mean of the sorted head values whose quantile midpoints are <= beta."""
    weights = tau.view(1, -1) <= beta
    weights[:, 0] = True
    values = quantiles.sort(dim=-1).values
    return (values * weights).sum(dim=-1, keepdim=True) / weights.sum(dim=-1, keepdim=True)


def _body(cfg, obs_dim, act_dim, low, high):
    z_dim = int(cfg["z_dim"])
    return {
        "encoder": HistoryEncoder(int(cfg["history_length"]), obs_dim, act_dim, z_dim, cfg["z_bounded"]),
        "forward_head": _mlp(obs_dim + act_dim + z_dim, int(cfg["fwd_hidden"]), obs_dim, layers=2),
        "probe": nn.Linear(z_dim, 2),
        "actor": Actor(obs_dim, z_dim, int(cfg["hidden"]), low, high),
    }


def _ema_weights(cfg):
    window = int(cfg["gate_window"])
    alpha = float(cfg["gate_ema"])
    # EMA initialized at zero over the last W completed transitions.
    return (alpha * (1 - alpha) ** np.arange(window - 1, -1, -1)).astype(np.float32)


def _gate_beta(u, cfg, calib):
    q50, q99 = calib["q50"], calib["q99"]
    floor = float(cfg["beta_min"])
    span = q99 - q50
    if span <= 0:
        scaled = np.asarray(u > q50, dtype=np.float32)
    else:
        scaled = np.clip((u - q50) / span, 0, 1)
    return np.clip(1 - (1 - floor) * scaled, floor, 1)


def _atomic_save(state, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp, pickle_protocol=4)
    tmp.replace(path)


def _trim_uncheckpointed_log(path, committed_step):
    """An interrupted process may have logged steps past its last checkpoint."""
    if not path.exists():
        return
    with path.open("r+", encoding="utf-8") as log:
        while True:
            offset = log.tell()
            line = log.readline()
            if not line:
                return
            if not line.endswith("\n") or json.loads(line)["step"] > committed_step:
                log.seek(offset)
                log.truncate()
                return


def _float_metrics(**metrics):
    names = [name for name, value in metrics.items() if value is not None]
    if not names:
        return metrics
    values = torch.stack([metrics[name].detach() for name in names]).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError(f"non-finite SR-RMA losses: {dict(zip(names, values.tolist()))}")
    return {**metrics, **dict(zip(names, values.tolist()))}


class _Training:
    def __init__(self, cfg, obs_dim, act_dim, low, high, device):
        self.cfg = cfg
        self.device = device
        self.modules = nn.ModuleDict(_body(cfg, obs_dim, act_dim, low, high)).to(device)
        self.q1 = Critic(obs_dim, act_dim, int(cfg["z_dim"]), int(cfg["hidden"]),
                         int(cfg["num_quantiles"])).to(device)
        self.q2 = Critic(obs_dim, act_dim, int(cfg["z_dim"]), int(cfg["hidden"]),
                         int(cfg["num_quantiles"])).to(device)
        self.targets = nn.ModuleList([copy.deepcopy(self.q1), copy.deepcopy(self.q2)])
        self.targets.requires_grad_(False)
        self.q_params = list(self.q1.parameters()) + list(self.q2.parameters())
        encoder_params = [p for part in ("encoder", "forward_head", "probe")
                          for p in self.modules[part].parameters()]
        self.enc_opt = torch.optim.Adam(encoder_params, lr=cfg["encoder_lr"])
        self.q_opt = torch.optim.Adam(self.q_params, lr=cfg["q_lr"])
        self.actor_opt = torch.optim.Adam(self.modules["actor"].parameters(), lr=cfg["policy_lr"])
        self.log_alpha = nn.Parameter(torch.zeros((), device=device))
        self.alpha_opt = (torch.optim.Adam([self.log_alpha], lr=cfg["q_lr"])
                          if cfg["autotune"] else None)
        self.target_entropy = -float(act_dim)
        n = int(cfg["num_quantiles"])
        self.tau = (torch.arange(n, dtype=torch.float32, device=device) + 0.5) / n
        self.obs_norm = RunningNorm(obs_dim, clip=cfg["obs_norm_clip"])
        self.delta_norm = RunningNorm(obs_dim, clip=cfg["obs_norm_clip"])
        # Attribution switches, both default on: every consumer of the history
        # representation goes through encode(), and the critic reads the true
        # mass/friction context. With the defaults the operations are those of
        # the frozen Full recipe (bitwise invariance is covered by tests).
        self.use_history = bool(cfg.get("use_history", True))
        self.critic_context = bool(cfg.get("critic_context", True))

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def norm_obs(self, x):
        return self.obs_norm.normalize(x) if self.cfg["obs_norm"] else x

    def zero_z(self, batch):
        return torch.zeros(batch, int(self.cfg["z_dim"]), device=self.device)

    def encode(self, hist):
        """History representation of a (batch, length, obs+act) tensor.

        An arm without history (use_history=False) has z = 0 everywhere, so its
        actor and critic see a constant in place of the representation.
        """
        if not self.use_history:
            return self.zero_z(len(hist))
        return self.modules["encoder"](hist)

    def histories(self, replay, idx):
        return self.tensor(replay.gather_history(
            idx, int(self.cfg["history_length"]),
            self.obs_norm if self.cfg["obs_norm"] else None))

    def alpha(self):
        if self.alpha_opt is not None:
            return self.log_alpha.detach().exp()
        return self.tensor(float(self.cfg.get("alpha", 0.01)))

    @torch.no_grad()
    def action(self, obs, raw_history, length, beta, predict=False):
        hist = raw_history.copy()
        if length and self.use_history:
            hist[-length:, :obs.size] = self.norm_obs(hist[-length:, :obs.size])
        z = self.encode(self.tensor(hist[None]))
        x = self.tensor(self.norm_obs(obs)[None])
        a, _ = self.modules["actor"].sample(x, z, self.tensor([[beta]]))
        prediction = None
        if predict:
            prediction = self.modules["forward_head"](torch.cat((x, a, z), dim=-1))[0].cpu().numpy()
        return a[0].cpu().numpy(), prediction

    def update_encoder(self, replay, rng, idx):
        cfg = self.cfg
        if not self.use_history:
            return self._update_without_history(replay, idx)
        hist = self.histories(replay, idx)
        z = self.modules["encoder"](hist)
        # lambda_probe == 0 is the no-probe ablation: skip reading the probe
        # labels and the probe loss so that branch carries no gradient at all.
        probe_loss = z.new_zeros(())
        if cfg["lambda_probe"]:
            context = self.tensor((replay.context[idx] - 1.0) / 0.1)
            probe_loss = F.mse_loss(self.modules["probe"](z), context)
        dyn_loss = z.new_zeros(())
        cons_loss = z.new_zeros(())
        if cfg["encoder_loss"] == "label":
            loss = probe_loss
        else:
            obs = replay.obs[idx]
            obs2 = replay.next_obs[idx]
            action = self.tensor(replay.action[idx])
            # detach_pred_grad is the no-dynamics-supervision ablation: the
            # prediction head still trains on z, but L_dyn no longer reaches
            # the history encoder. Consistency and probe keep the plain z.
            supervision = z.detach() if cfg.get("detach_pred_grad") else z
            pred = self.modules["forward_head"](
                torch.cat((self.tensor(self.norm_obs(obs)), action, supervision), dim=-1))
            dyn_loss = F.mse_loss(pred, self.tensor(self.delta_norm.normalize(obs2 - obs)))
            other = replay.sample_same_episode(idx, rng)
            with torch.no_grad():
                target_z = self.modules["encoder"](self.histories(replay, other))
            eligible = self.tensor((replay.t_in_ep[idx] >= 10) &
                                   (replay.t_in_ep[other] >= 10))
            distances = (z - target_z).square().mean(dim=-1)
            cons_loss = (distances * eligible).sum() / eligible.sum().clamp_min(1.0)
            loss = (cfg["lambda_dyn"] * dyn_loss + cfg["lambda_cons"] * cons_loss
                    + cfg["lambda_probe"] * probe_loss)
        self.enc_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.enc_opt.step()
        return dyn_loss.detach(), cons_loss.detach(), probe_loss.detach()

    def _update_without_history(self, replay, idx):
        """No history representation: the encoder and probe are never updated.

        A gated arm still trains its forward head on z = 0, because the gate
        reads that head's prediction error. Any other arm skips the step and
        reports L_dyn, L_cons and L_probe as zero.
        """
        if self.cfg["risk"] != "gated":
            zero = self.zero_z(len(idx)).new_zeros(())
            return zero, zero, zero
        obs = replay.obs[idx]
        action = self.tensor(replay.action[idx])
        pred = self.modules["forward_head"](
            torch.cat((self.tensor(self.norm_obs(obs)), action, self.zero_z(len(idx))), dim=-1))
        dyn_loss = F.mse_loss(pred, self.tensor(self.delta_norm.normalize(replay.next_obs[idx] - obs)))
        self.enc_opt.zero_grad(set_to_none=True)
        dyn_loss.backward()
        self.enc_opt.step()
        return dyn_loss.detach(), dyn_loss.new_zeros(()), dyn_loss.new_zeros(())

    def update_policy(self, replay, idx, global_step):
        cfg = self.cfg
        obs = self.tensor(self.norm_obs(replay.obs[idx]))
        obs2 = self.tensor(self.norm_obs(replay.next_obs[idx]))
        action = self.tensor(replay.action[idx])
        context = self.tensor((replay.context[idx] - 1.0) / 0.1)
        if not self.critic_context:
            context = torch.zeros_like(context)  # nopriv arm: the critic is not told the parameters
        beta = self.tensor(replay.beta[idx]).reshape(-1, 1)
        reward = self.tensor(replay.reward[idx]).reshape(-1, 1)
        terminated = self.tensor(replay.terminated[idx]).reshape(-1, 1)
        actor = self.modules["actor"]
        with torch.no_grad():
            if self.use_history:
                hist = self.histories(replay, idx)
                next_row = torch.cat((obs2, action), dim=-1).unsqueeze(1)
                next_hist = torch.cat((hist[:, 1:], next_row), dim=1)
                z = self.encode(hist)
                z2 = self.encode(next_hist)
            else:
                z = z2 = self.zero_z(len(idx))
            a2, logp2 = actor.sample(obs2, z2, beta)
            v2 = torch.minimum(*(q(obs2, a2, context, z2, beta) for q in self.targets))
            target = reward + cfg["gamma"] * (1 - terminated) * (v2 - self.alpha() * logp2)
        q1_pred = self.q1(obs, action, context, z, beta)
        q2_pred = self.q2(obs, action, context, z, beta)
        q_loss = (_quantile_huber_loss(q1_pred, target, self.tau, cfg["quantile_kappa"])
                  + _quantile_huber_loss(q2_pred, target, self.tau, cfg["quantile_kappa"]))
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_params, cfg["grad_clip_critic"], error_if_nonfinite=True)
        self.q_opt.step()
        actor_loss = None
        frequency = int(cfg["policy_frequency"])
        if global_step % frequency == 0:
            self.q1.requires_grad_(False)
            self.q2.requires_grad_(False)
            try:
                for _ in range(frequency):
                    pi, log_pi = actor.sample(obs, z, beta)
                    q = torch.minimum(self.q1(obs, pi, context, z, beta),
                                      self.q2(obs, pi, context, z, beta))
                    actor_loss = (self.alpha() * log_pi - lower_tail(q, beta, self.tau)).mean()
                    self.actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    self.actor_opt.step()
                    if self.alpha_opt is not None:
                        with torch.no_grad():
                            _, fresh_log_pi = actor.sample(obs, z, beta)
                        alpha_loss = (-self.log_alpha.exp() * (fresh_log_pi + self.target_entropy)).mean()
                        self.alpha_opt.zero_grad(set_to_none=True)
                        alpha_loss.backward()
                        self.alpha_opt.step()
            finally:
                self.q1.requires_grad_(True)
                self.q2.requires_grad_(True)
        with torch.no_grad():
            for source, target_net in zip((self.q1, self.q2), self.targets):
                for p, t in zip(source.parameters(), target_net.parameters()):
                    t.lerp_(p, cfg["tau"])
        return q_loss.detach(), actor_loss.detach() if actor_loss is not None else None

    @torch.no_grad()
    def calibrate(self, replay, rng):
        cfg = self.cfg
        window = int(cfg["gate_window"])
        if cfg["risk"] != "gated":
            return {"samples": 0, "q50": 0.0, "q99": 0.0}
        available = np.flatnonzero((replay.gain_on[:replay.ptr] == 0)
                                   & (replay.t_in_ep[:replay.ptr] >= window))
        if not available.size:
            raise ValueError("gate calibration needs unperturbed training histories spanning the window")
        n = min(int(cfg["gate_calib_samples"]), available.size)
        chosen = rng.choice(available, size=n, replace=False)
        offsets = np.arange(window, 0, -1)
        weights = _ema_weights(cfg)
        previous_steps, index = np.unique((chosen[:, None] - offsets).ravel(), return_inverse=True)
        errors = np.empty(len(previous_steps), dtype=np.float32)
        for start in range(0, len(previous_steps), 512):
            previous = previous_steps[start:start + 512]
            z = self.encode(self.histories(replay, previous) if self.use_history else previous)
            obs = replay.obs[previous]
            action = self.tensor(replay.action[previous])
            prediction = self.modules["forward_head"](
                torch.cat((self.tensor(self.norm_obs(obs)), action, z), dim=-1))
            target = self.tensor(self.delta_norm.normalize(replay.next_obs[previous] - obs))
            errors[start:start + len(previous)] = (prediction - target).square().mean(dim=-1).cpu().numpy()
        rolling = errors[index].reshape(-1, window) @ weights
        if not np.isfinite(rolling).all():
            raise FloatingPointError("non-finite SR-RMA gate calibration errors")
        q50, q99 = np.percentile(rolling, [50, 99]).tolist()
        return {"q50": q50, "q99": q99, "samples": n}

    def state_dict(self):
        return {
            **self.inference_state(),
            "critics": [self.q1.state_dict(), self.q2.state_dict()],
            "targets": self.targets.state_dict(),
            "encoder_optimizer": self.enc_opt.state_dict(),
            "critic_optimizer": self.q_opt.state_dict(),
            "actor_optimizer": self.actor_opt.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "alpha_optimizer": self.alpha_opt.state_dict() if self.alpha_opt is not None else None,
        }

    def inference_state(self):
        return {
            **{name: part.state_dict() for name, part in self.modules.items()},
            "obs_norm": self.obs_norm.state_dict(),
            "delta_norm": self.delta_norm.state_dict(),
        }

    def load_state_dict(self, state):
        for name, part in self.modules.items():
            part.load_state_dict(state[name])
        self.obs_norm.load_state_dict(state["obs_norm"])
        self.delta_norm.load_state_dict(state["delta_norm"])
        self.q1.load_state_dict(state["critics"][0])
        self.q2.load_state_dict(state["critics"][1])
        self.targets.load_state_dict(state["targets"])
        self.enc_opt.load_state_dict(state["encoder_optimizer"])
        self.q_opt.load_state_dict(state["critic_optimizer"])
        self.actor_opt.load_state_dict(state["actor_optimizer"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        if self.alpha_opt is not None:
            self.alpha_opt.load_state_dict(state["alpha_optimizer"])


def _configuration(cfg):
    from ..config import SR_RMA_BASE

    return {**SR_RMA_BASE, **cfg}


def _signature(task, seed, cfg):
    runtime = {"stop_after", "device", "eval_mode", "analysis_only", "trace", "code_sha",
               "allow_preview", "preview_every", "snapshot_every"}
    return {"task": task, "seed": seed, "cfg": {k: v for k, v in cfg.items() if k not in runtime}}


def train(job_dir, task, seed, cfg):
    cfg = _configuration(cfg)
    budget = int(cfg["budget"])
    stop = int(cfg.get("stop_after", budget))
    if not 0 < stop <= budget or cfg["stage_mode"] != "concurrent":
        raise ValueError("SR-RMA requires a concurrent stage and 0 < stop_after <= budget")
    if not 0 < float(cfg["beta_min"]) <= 1 or int(cfg["gate_window"]) < 1:
        raise ValueError("invalid risk level or gate window")
    if cfg["encoder_loss"] not in ("label", "dyn") or cfg["risk"] not in ("none", "fixed", "gated"):
        raise ValueError("unknown encoder loss or risk mode")
    if cfg["encoder_loss"] == "label" and not cfg["lambda_probe"]:
        raise ValueError("label encoder loss requires the probe term")
    if "detach_pred_grad" in cfg and not isinstance(cfg["detach_pred_grad"], bool):
        raise ValueError("detach_pred_grad must be a boolean")
    for key in ("use_history", "critic_context"):
        if key in cfg and not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be a boolean")
    if cfg.get("use_history", True) is False and cfg.get("detach_pred_grad"):
        raise ValueError("use_history=False has no encoder gradient to detach")
    if ("snapshot_every" in cfg and (isinstance(cfg["snapshot_every"], bool)
                                     or not isinstance(cfg["snapshot_every"], int)
                                     or cfg["snapshot_every"] < 1)):
        raise ValueError("snapshot_every must be a positive integer")
    snapshot_every = int(cfg.get("snapshot_every", 0))
    gate_train_probability = float(cfg.get("gate_train_probability", 0.0))
    gate_train_start = int(cfg.get("gate_train_start", 200_000))
    gate_train_calib_interval = int(cfg.get("gate_train_calib_interval", 50_000))
    if not 0 <= gate_train_probability <= 1:
        raise ValueError("gate_train_probability must be in [0, 1]")
    if gate_train_probability and (cfg["risk"] != "gated" or gate_train_calib_interval < 1
                                   or gate_train_start < int(cfg["learning_starts"])
                                   or gate_train_start <= int(cfg["gate_window"])):
        raise ValueError("online training gate requires the gated risk mode and a completed warmup")
    job = Path(job_dir)
    ckpt = job / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    final_path, state_path = ckpt / "final.pt", ckpt / "train_state.pt"
    preview_path, snapshot_dir = ckpt / "preview.pt", ckpt / "snapshots"
    counts_path = job / "counters.json"
    progress, episode_log = job / "progress.jsonl", job / "train_episodes.jsonl"
    signature = _signature(task, seed, cfg)
    if final_path.exists():
        payload = torch.load(final_path, map_location="cpu", weights_only=False)
        if payload["signature"] != signature or payload["real_transitions"] != budget:
            raise ValueError("incompatible completed SR-RMA job")
        _atomic_json(str(counts_path), payload["counters"])
        return

    device = torch.device(cfg["device"])
    _seed_everything(seed)
    episode_rng = np.random.default_rng(seed + 7919)
    replay_rng = np.random.default_rng(seed + 2137)
    gate_episode_rng = np.random.default_rng(seed + 12289)
    env = make_train_env(task, seed, context_out=True)
    env.action_space.seed(seed)
    try:
        obs_dim = int(env.observation_space.shape[0])
        act_dim = int(env.action_space.shape[0])
        low, high = env.action_space.low, env.action_space.high
        model = _Training(cfg, obs_dim, act_dim, low, high, device)
        replay = SeqReplay(budget, obs_dim, act_dim)
        length = int(cfg["history_length"])
        history = np.zeros((length, obs_dim + act_dim), dtype=np.float32)
        weights = _ema_weights(cfg)
        gate_errors = np.zeros(len(weights), dtype=np.float32)
        gate_calib, gate_calibrated_at = None, -gate_train_calib_interval
        start, prev_elapsed, episodes, abandoned, newly_abandoned = 0, 0.0, 0, 0, 0
        last_return, last_length = None, None
        if state_path.exists():
            payload = torch.load(state_path, map_location="cpu", weights_only=False)
            if payload["signature"] != signature:
                raise ValueError("incompatible SR-RMA resume metadata")
            replay.load_state_dict(payload["replay"])
            start = int(payload["counters"]["real_transitions"])
            if replay.ptr != start or not 0 <= start <= budget:
                raise ValueError("SR-RMA checkpoint replay and transition count disagree")
            model.load_state_dict(payload["training"])
            _set_rng_states(payload["rng"])
            _restore_env_rng(env, payload["env_rng"])
            env.action_space.np_random.bit_generator.state = payload["action_rng"]
            episode_rng.bit_generator.state = payload["episode_rng"]
            replay_rng.bit_generator.state = payload["replay_rng"]
            if "gate_episode_rng" in payload:
                gate_episode_rng.bit_generator.state = payload["gate_episode_rng"]
                gate_calib = payload["online_gate_calib"]
                gate_calibrated_at = payload["online_gate_calibrated_at"]
            episodes = payload["counters"]["episodes"]
            newly_abandoned = payload["partial_episode"] if start < stop else 0
            abandoned = payload["counters"]["abandoned_episode_steps"] + newly_abandoned
            prev_elapsed = payload["elapsed"]
            last_return, last_length = payload["last_return"], payload["last_length"]
            replay.end_episode()
            del payload
        _trim_uncheckpointed_log(progress, start)
        _trim_uncheckpointed_log(episode_log, start)
        t_start = time.monotonic()
        ep_return, ep_len = 0.0, 0
        next_reset = True
        metrics = dict(q_loss=None, actor_loss=None, L_dyn=None, L_cons=None, L_probe=None)

        def counters(step):
            return {"real_transitions": step, "episodes": episodes,
                    "abandoned_episode_steps": abandoned}

        def save_state(step):
            counts = counters(step)
            _atomic_save({
                "signature": signature, "counters": counts, "training": model.state_dict(),
                "replay": replay.state_dict(), "rng": _rng_states(), "env_rng": _env_rng_state(env),
                "action_rng": env.action_space.np_random.bit_generator.state,
                "episode_rng": episode_rng.bit_generator.state,
                "replay_rng": replay_rng.bit_generator.state, "partial_episode": ep_len,
                "gate_episode_rng": gate_episode_rng.bit_generator.state,
                "online_gate_calib": gate_calib, "online_gate_calibrated_at": gate_calibrated_at,
                "last_return": last_return, "last_length": last_length,
                "elapsed": prev_elapsed + time.monotonic() - t_start,
            }, state_path)

        def calibrate(step):
            # Diagnostic snapshots must not advance any RNG used for training.
            calibration_rng = np.random.default_rng(np.random.SeedSequence([seed, step, 4987]))
            return model.calibrate(replay, calibration_rng)

        def save_policy(path, step):
            _atomic_save({
                **model.inference_state(), "signature": signature, "cfg": cfg,
                "task": task, "seed": seed, "obs_dim": obs_dim, "act_dim": act_dim,
                "action_low": low, "action_high": high, "gate_calib": calibrate(step),
                "code_sha": cfg.get("code_sha"), "real_transitions": step, "counters": counters(step),
            }, path)

        if start >= stop and start < budget:
            if start == stop:
                if cfg.get("allow_preview", False):
                    save_policy(preview_path, start)
                _atomic_json(str(counts_path), counters(start))
            return

        if 0 < start < stop:
            _append_jsonl(progress, {"step": start, "event": "resume",
                                     "newly_abandoned_episode_steps": newly_abandoned,
                                     "abandoned_episode_steps": abandoned})

        preview_every = int(cfg.get("preview_every", 0))
        for global_step in range(start, stop):
            if next_reset:
                raw_obs, _ = env.reset(seed=seed if global_step == 0 else None)
                obs = np.asarray(raw_obs, dtype=np.float32)
                context = _current_context(env)
                beta = 1.0
                if cfg["risk"] != "none" and episode_rng.random() >= cfg["p_beta_one"]:
                    beta = float(episode_rng.uniform(cfg["beta_min"], 1.0))
                gain = None
                if cfg["action_pert"] and episode_rng.random() < cfg["p_pert"]:
                    gain = episode_rng.uniform(cfg["gain_low"], cfg["gain_high"], act_dim).astype(np.float32)
                online_gate = (gate_train_probability > 0 and global_step >= gate_train_start
                               and gate_episode_rng.random() < gate_train_probability)
                if online_gate:
                    if global_step - gate_calibrated_at >= gate_train_calib_interval:
                        gate_calib = calibrate(global_step)
                        gate_calibrated_at = global_step
                    gate_errors.fill(0)
                history.fill(0)
                next_reset = False

            prediction = None
            if global_step < int(cfg["learning_starts"]):
                action = np.asarray(env.action_space.sample(), dtype=np.float32)
            else:
                if online_gate:
                    beta = float(cfg["gate_beta_init"])
                    if ep_len >= len(weights):
                        beta = float(_gate_beta(gate_errors @ weights, cfg, gate_calib))
                action, prediction = model.action(obs, history, min(ep_len, length), beta, predict=online_gate)
            executed = np.clip(action * gain, low, high) if gain is not None else action
            raw_obs2, reward, term, trunc, _ = env.step(executed)
            obs2 = np.asarray(raw_obs2, dtype=np.float32)
            if not np.isfinite(obs2).all() or not np.isfinite(reward):
                raise FloatingPointError("non-finite MuJoCo transition in SR-RMA")
            delta = obs2 - obs
            if prediction is not None:
                gate_errors[:-1] = gate_errors[1:]
                gate_errors[-1] = np.square(prediction - model.delta_norm.normalize(delta)).mean()
            replay.add(obs, obs2, action, reward, term, trunc, context, beta, gain is not None)
            model.obs_norm.update(obs)
            model.delta_norm.update(delta)
            history[:-1] = history[1:]
            history[-1, :obs_dim] = obs2
            history[-1, obs_dim:] = action
            obs = obs2
            ep_len += 1
            ep_return += float(reward)

            if global_step >= int(cfg["learning_starts"]):
                for _ in range(int(cfg["utd"])):
                    idx = replay_rng.integers(replay.ptr, size=int(cfg["batch_size"]))
                    enc_idx = idx
                    if cfg["encoder_batch"] != cfg["batch_size"]:
                        enc_idx = replay_rng.integers(replay.ptr, size=int(cfg["encoder_batch"]))
                    dyn, cons, lp = model.update_encoder(replay, replay_rng, enc_idx)
                    q_loss, new_actor = model.update_policy(replay, idx, global_step)
                    metrics.update(q_loss=q_loss, L_dyn=dyn, L_cons=cons, L_probe=lp)
                    if new_actor is not None:
                        metrics["actor_loss"] = new_actor

            if term or trunc:
                episodes += 1
                last_return, last_length = ep_return, ep_len
                ep_len, ep_return = 0, 0.0
                next_reset = True
                _append_jsonl(episode_log, {"step": global_step + 1, "episode_return": last_return,
                                            "episode_length": last_length, "beta": beta,
                                            "gain_on": gain is not None, "online_gate": online_gate})
            step = global_step + 1
            if step % int(cfg["log_freq"]) == 0 or step == stop:
                elapsed = max(time.monotonic() - t_start, 1e-9)
                _append_jsonl(progress, {
                    "step": step, "episode_return": last_return, "episode_length": last_length,
                    "beta": beta, "gain_on": gain is not None, "alpha": model.alpha().item(),
                    "online_gate": online_gate, "use_history": model.use_history,
                    "critic_context": model.critic_context,
                    "sps": (step - start) / elapsed, "elapsed": prev_elapsed + elapsed,
                    **_float_metrics(**metrics),
                })
            if snapshot_every and step % snapshot_every == 0 and step < budget:
                # Inference-only copy for learning curves. It is written before
                # the resume state so an interruption between the two rewrites
                # it from the same deterministic trajectory.
                snapshot_dir.mkdir(exist_ok=True)
                save_policy(snapshot_dir / f"snapshot_{step}.pt", step)
            state_due = step % int(cfg["save_interval"]) == 0 or step == stop
            if state_due:
                save_state(step)
            if step < budget and ((preview_every > 0 and step % preview_every == 0)
                                  or (step == stop and cfg.get("allow_preview", False))):
                save_policy(preview_path, step)
            if state_due and step < budget:
                _atomic_json(str(counts_path), counters(step))

        if stop == budget:
            save_policy(final_path, budget)
            _atomic_json(str(counts_path), counters(budget))
            state_path.unlink(missing_ok=True)
    finally:
        env.close()


class SREvalAdapter:
    """Frozen deterministic policy; only active observations advance its state."""

    def __init__(self, modules, cfg, obs_dim, act_dim, device, obs_norm, delta_norm, gate_calib):
        self.modules = nn.ModuleDict(modules).to(device).eval()
        self.modules.requires_grad_(False)
        self.cfg, self.obs_dim, self.act_dim = cfg, obs_dim, act_dim
        self.device, self.obs_norm, self.delta_norm = device, obs_norm, delta_norm
        self.gate_calib = gate_calib
        self.history_length = int(cfg["history_length"])
        self.window = int(cfg["gate_window"])
        self._weights = _ema_weights(cfg)
        self.mode = cfg.get("eval_mode", "gated")
        self.use_history = bool(cfg.get("use_history", True))
        if self.mode not in ("gated", "beta1", "betamin", "oracle_gate"):
            raise ValueError(f"unknown evaluation mode: {self.mode}")
        if self.mode == "oracle_gate" and not cfg.get("analysis_only", False):
            raise ValueError("oracle_gate is restricted to the analysis protocol")
        self.oracle_distance = None
        self.trace_enabled = bool(cfg.get("trace", False))
        self.traces = []
        self._resize(0)

    def _resize(self, n):
        self.history = np.zeros((n, self.history_length, self.obs_dim + self.act_dim), dtype=np.float32)
        self.prev_obs = np.zeros((n, self.obs_dim), dtype=np.float32)
        self.prev_pred = np.zeros_like(self.prev_obs)
        self.prev_actions = np.zeros((n, self.act_dim), dtype=np.float32)
        self.pending = np.zeros(n, dtype=bool)
        self.errors = np.zeros((n, self.window), dtype=np.float32)
        self.steps_in_ep = np.zeros(n, dtype=np.int64)
        self.u = np.zeros(n, dtype=np.float32)
        self.beta = np.full(n, self.cfg["gate_beta_init"], dtype=np.float32)

    def set_oracle_distance(self, distance):
        if self.mode != "oracle_gate":
            raise ValueError("ordinary SR-RMA evaluation does not accept privileged data")
        self.oracle_distance = float(distance)

    def set_trace(self, enabled=True):
        self.trace_enabled = enabled

    def reset_trace(self):
        self.traces.clear()

    def _normalize_obs(self, obs):
        return self.obs_norm.normalize(obs) if self.cfg["obs_norm"] else obs

    def _tensor(self, array):
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def _encode(self, history):
        """z used by the actor and the forward head; zero without history."""
        if not self.use_history:
            return torch.zeros(len(history), self.modules["probe"].in_features, device=self.device)
        return self.modules["encoder"](self._tensor(history))

    def reset_episodes(self, mask):
        mask = np.asarray(mask, dtype=bool)
        if len(mask) != len(self.pending):
            self._resize(len(mask))
        self.history[mask] = 0
        self.prev_obs[mask] = self.prev_pred[mask] = 0
        self.prev_actions[mask] = 0
        self.pending[mask] = False
        self.errors[mask] = 0
        self.steps_in_ep[mask] = 0
        self.u[mask] = 0
        self.beta[mask] = self.cfg["gate_beta_init"]

    def _betas(self, ids):
        override = self.cfg.get("fixed_beta_eval")
        if override is not None:
            return np.full(len(ids), override, dtype=np.float32)
        if self.mode == "beta1" or self.cfg["risk"] == "none":
            return np.ones(len(ids), dtype=np.float32)
        if self.mode == "betamin" or self.cfg["risk"] == "fixed":
            return np.full(len(ids), self.cfg["beta_min"], dtype=np.float32)
        if self.mode == "oracle_gate":
            if self.oracle_distance is None:
                raise ValueError("oracle analysis must set the condition distance before evaluation")
            strength = np.clip(self.oracle_distance / float(self.cfg.get("oracle_distance_scale", 0.1)), 0, 1)
            return np.full(len(ids), 1 - (1 - self.cfg["beta_min"]) * strength, dtype=np.float32)
        gate = _gate_beta(self.u[ids], self.cfg, self.gate_calib)
        return np.where(self.steps_in_ep[ids] >= self.window, gate, self.cfg["gate_beta_init"])

    @torch.no_grad()
    def act(self, obs, active):
        obs = np.atleast_2d(np.asarray(obs, dtype=np.float32))
        active = np.asarray(active, dtype=bool)
        if active.shape != (len(obs),):
            raise ValueError("active must contain one flag per evaluation environment")
        if len(self.pending) != len(obs):
            self._resize(len(obs))
        ids = np.flatnonzero(active)
        actions = np.zeros((len(obs), self.act_dim), dtype=np.float32)
        advance = np.flatnonzero(self.pending & active)
        if advance.size:
            delta = self.delta_norm.normalize(obs[advance] - self.prev_obs[advance])
            error = np.square(self.prev_pred[advance] - delta).mean(axis=-1)
            self.errors[advance, :-1] = self.errors[advance, 1:]
            self.errors[advance, -1] = error
            self.u[advance] = self.errors[advance] @ self._weights
            self.history[advance, :-1] = self.history[advance, 1:]
            self.history[advance, -1, :self.obs_dim] = self._normalize_obs(obs[advance])
            self.history[advance, -1, self.obs_dim:] = self.prev_actions[advance]
            self.steps_in_ep[advance] += 1
        self.pending[:] = active
        if ids.size:
            beta = self._betas(ids).astype(np.float32, copy=False)
            self.beta[ids] = beta
            x = self._tensor(self._normalize_obs(obs[ids]))
            z = self._encode(self.history[ids])
            a = self.modules["actor"].deterministic(x, z, self._tensor(beta[:, None]))
            prediction = self.modules["forward_head"](torch.cat((x, a, z), dim=-1))
            actions[ids] = a.cpu().numpy()
            self.prev_actions[ids] = actions[ids]
            self.prev_pred[ids] = prediction.cpu().numpy()
            self.prev_obs[ids] = obs[ids]
            if self.trace_enabled:
                c = 1 + 0.1 * self.modules["probe"](z).cpu().numpy()
                for pos, i in enumerate(ids):
                    if i >= 3:
                        continue
                    self.traces.append({
                        "episode_idx": int(i), "step": int(self.steps_in_ep[i]),
                        "beta": float(beta[pos]), "u": float(self.u[i]),
                        "mass_mult_est": float(c[pos, 0]), "friction_mult_est": float(c[pos, 1]),
                    })
        return actions


def load_adapter_file(checkpoint, task, seed, cfg):
    """Frozen adapter from one inference-only file (final, preview or snapshot)."""
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (payload["task"], payload["seed"]) != (task, seed):
        raise ValueError("SR-RMA checkpoint task or seed does not match evaluation")
    overrides = {"device", "eval_mode", "fixed_beta_eval", "analysis_only", "trace", "oracle_distance_scale"}
    model_cfg = {**payload["cfg"], **{k: v for k, v in cfg.items() if k in overrides}}
    obs_dim, act_dim = payload["obs_dim"], payload["act_dim"]
    modules = _body(model_cfg, obs_dim, act_dim, payload["action_low"], payload["action_high"])
    for name, part in modules.items():
        part.load_state_dict(payload[name])
    obs_norm = RunningNorm(obs_dim, clip=model_cfg["obs_norm_clip"])
    delta_norm = RunningNorm(obs_dim, clip=model_cfg["obs_norm_clip"])
    obs_norm.load_state_dict(payload["obs_norm"])
    delta_norm.load_state_dict(payload["delta_norm"])
    return SREvalAdapter(modules, model_cfg, obs_dim, act_dim, torch.device(model_cfg["device"]),
                         obs_norm, delta_norm, payload["gate_calib"])


def load_eval_adapter(job_dir, task, seed, cfg):
    ckpt_dir = Path(job_dir) / "ckpt"
    checkpoint = ckpt_dir / "final.pt"
    if not checkpoint.exists() and cfg.get("allow_preview", False):
        checkpoint = ckpt_dir / "preview.pt"
    return load_adapter_file(checkpoint, task, seed, cfg)
