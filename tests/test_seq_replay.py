import numpy as np
import pytest

from mujoco_baselines.algos.seq_replay import SeqReplay
from mujoco_baselines.common.running_norm import RunningNorm


def populate(replay, episodes):
    positions = []
    for length, final_flag in episodes:
        for step in range(length):
            idx = replay.ptr
            obs = np.array([idx + 1, -idx], dtype=np.float32)
            next_obs = np.array([idx + 2, -(idx + 1)], dtype=np.float32)
            action = np.array([0.3 * idx], dtype=np.float32)
            done = step == length - 1
            replay.add(obs, next_obs, action, float(idx), done and final_flag == "term",
                       done and final_flag == "trunc", [1.0, 0.9], 1.0, False)
            positions.append((next_obs, action, step))
    return positions


@pytest.mark.parametrize("use_norm", [False, True])
def test_histories_match_online_roll_and_next_shift(use_norm):
    replay = SeqReplay(12, 2, 1)
    episodes = [(4, "term"), (1, "trunc"), (5, None)]
    positions = populate(replay, episodes)
    norm = RunningNorm(2) if use_norm else None
    if norm is not None:
        norm.update(np.array([[2.0, -4.0], [6.0, 2.0], [3.0, 0.3]]))
    online = np.zeros((3, 3), np.float32)
    histories = replay.gather_history(np.arange(len(positions)), 3, norm)
    for index, (next_obs, action, step) in enumerate(positions):
        if step == 0:
            online.fill(0)
        np.testing.assert_array_equal(histories[index], online)
        obs = norm.normalize(next_obs) if norm is not None else next_obs
        online = np.concatenate((online[1:], np.r_[obs, action][None, :]))
        if index + 1 < len(positions) and positions[index + 1][2] == step + 1:
            np.testing.assert_array_equal(histories[index + 1], online)
    np.testing.assert_array_equal(replay.ep_start[:10], [0] * 4 + [4] + [5] * 5)
    assert replay.terminated[3] and replay.truncated[4]


def test_same_episode_positions_exclude_source_when_possible():
    replay = SeqReplay(12, 2, 1)
    populate(replay, [(4, "term"), (1, "trunc"), (5, None)])
    indices = np.tile(np.arange(10), 100)
    picked = replay.sample_same_episode(indices, np.random.default_rng(123))
    np.testing.assert_array_equal(replay.ep_start[picked], replay.ep_start[indices])
    np.testing.assert_array_equal(picked[indices == 4], 4)
    assert np.all(picked[indices != 4] != indices[indices != 4])
    assert set(picked[indices == 9]) == set(range(5, 9))


def test_replay_checkpoint_keeps_open_episode_and_can_split_on_reset():
    original = SeqReplay(8, 2, 1)
    populate(original, [(2, "trunc"), (3, None)])
    restored = SeqReplay(8, 2, 1)
    restored.load_state_dict(original.state_dict())
    assert len(restored) == 5
    indices = np.arange(5)
    np.testing.assert_array_equal(restored.gather_history(indices), original.gather_history(indices))
    np.testing.assert_array_equal(restored.sample_same_episode(indices, np.random.default_rng(9)),
                                  original.sample_same_episode(indices, np.random.default_rng(9)))
    sample = (np.ones(2), np.ones(2), np.ones(1), 0, False, False, [1, 1], 1, False)
    restored.add(*sample)
    assert restored.ep_start[5] == 2 and restored.t_in_ep[5] == 3
    restored.end_episode()
    restored.add(*sample)
    assert restored.ep_start[6] == 6 and restored.t_in_ep[6] == 0
    np.testing.assert_array_equal(restored.gather_history([6]), 0)


def test_norm_welford_matches_population_stats_across_checkpoints():
    data = np.array([[3.0, 1.0], [5.0, -3.0], [6.0, -2.0], [12.0, 5.0]])
    norm = RunningNorm(2, clip=2.0)
    norm.update(data[0])
    norm.update(data[1:3])
    other = RunningNorm((2,), clip=2.0)
    other.load_state_dict(norm.state_dict())
    other.update(data[3])
    assert other.count == 4
    np.testing.assert_allclose(other.mean, data.mean(0), atol=1e-14)
    np.testing.assert_allclose(other.variance, data.var(0), atol=1e-14)
    expected = np.clip((data - data.mean(0)) / np.sqrt(data.var(0) + 1e-8), -2, 2)
    np.testing.assert_allclose(other.normalize(data), expected, rtol=1e-6)
    np.testing.assert_array_equal(other.normalize([[1000, -1000]]), [[2.0, -2.0]])
    assert norm.count == 3
