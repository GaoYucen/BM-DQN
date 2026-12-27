import numpy as np

from deploy import inputs, torch
from env import play
from traces import CFG


def balance_fit(c, m, cores, memory, n):
    """Independent Python reference. Use strict improvement to keep the first valid tie."""
    best = -float("inf")
    index = -1
    for i in range(n):
        if m >= 16:
            if cores[i].min() * 2 < c or memory[i].min() * 2 < m:
                continue
            value = -(cores[i].sum() / 40 + memory[i].sum() / 90)
            if value > best:
                best, index = value, 2 * i
        else:
            for j in (0, 1):
                if cores[i, j] < c or memory[i, j] < m:
                    continue
                value = (cores[i, j] - cores[i, 1 - j]) / 40 + (
                    memory[i, j] - memory[i, 1 - j]
                ) / 90
                if value > best:
                    best, index = value, 2 * i + j
    return index


def upper_check(data, idx, n):
    # Direct prefix changes indexed by known creation rows; unpaired deletions contribute zero.
    created = np.full(241744, -1, dtype=int)
    add = data[:, 3] == 0
    created[data[add, 0]] = np.flatnonzero(add)
    delta = data[:, 1:3].astype(np.int64) * (1 - 2 * data[:, 3:4])
    birth = created[data[:, 0]]
    for t, limit in idx:
        sl = slice(t, t + CFG["horizon"])
        use = (delta[sl] * (birth[sl] >= t)[:, None]).cumsum(0)
        bad = np.flatnonzero((use[:, 0] > 80 * n) | (use[:, 1] > 180 * n))
        assert len(bad) and int(add[t : t + bad[0]].sum()) == limit


@torch.inference_mode()
def replay(data, n, t, policy, seed, result):
    """Python placement, deletion and terminal accounting independent of roll()."""
    learning = not isinstance(policy, int)
    actual, acts, features, global_state = play(
        data,
        [t],
        n,
        policy.export() if learning else policy,
        True,
        seed=seed,
        retry=learning and policy.unmasked,
    )
    assert np.array_equal(actual, result)
    if learning:
        q = policy(
            torch.from_numpy(features).double(), torch.from_numpy(global_state).double()
        )
        order = torch.argsort(q, dim=1, descending=True, stable=True).numpy()
    free = np.tile([40, 90], (2 * n, 1))
    state = 1 + seed * 241744 + int(t)
    live = {}
    count = 0
    for j in range(int(t), int(t) + CFG["horizon"]):
        vm, c, m, remove = data[j].tolist()
        if remove:
            if vm in live:
                slots, need = live.pop(vm)
                assert np.array_equal(need * len(slots), [c, m])
                free[slots] += need
                assert (free <= [40, 90]).all()
            continue
        width = 2 if m >= 16 else 1
        need = np.array([c, m]) // width
        feasible = np.all(free >= need, axis=1)
        candidates = (
            np.flatnonzero(feasible)
            if width == 1
            else 2 * np.flatnonzero(feasible.reshape(n, 2).all(axis=1))
        ).tolist()
        if not candidates:
            cpu, mem = np.array([80 * n, 180 * n]) - free.sum(0)
            assert [count, j, cpu, mem, c, m] == actual.tolist()
            return count
        if learning:
            x, g = inputs(free.tolist(), c, m)
            assert np.array_equal(features[count], x)
            assert np.array_equal(global_state[count], g)
            action = next(a for a in order[count] if a in candidates)
        elif policy == 0:
            action = balance_fit(
                c, m, free[:, 0].reshape(n, 2), free[:, 1].reshape(n, 2), n
            )
        elif policy == 3:
            action = candidates[0]
        elif policy == 4:

            def remaining(a, width=width):
                c0, m0 = free[a : a + width].sum(0)
                return c0 / 40 + m0 / 90

            action = min(candidates, key=remaining)
        else:
            assert policy == 5
            size = len(candidates)
            while True:
                state = state * 48271 % 2147483647
                if state - 1 < 2147483646 // size * size:
                    break
            action = candidates[(state - 1) % size]
        assert action == acts[count] and vm not in live and action in candidates
        slots = list(range(int(action), int(action) + width))
        free[slots] -= need
        assert free.min() >= 0
        live[vm] = (slots, need)
        count += 1
    raise AssertionError("censored before natural failure")
