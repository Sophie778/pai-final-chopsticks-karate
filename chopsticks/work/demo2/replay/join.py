"""Chunk replay with one-sided boundary derivatives, no future block."""
import numpy as np


def joined(actions, hand):
    start = np.zeros(26)
    for i in range(0, len(actions), 10):
        block = actions[i:i+10].astype(np.float64)
        hands = np.vstack((hand, block[:, 6:]))
        inc = np.column_stack((block[:, :6], np.diff(hands, axis=0)))
        # Backward derivative through the four most recent knots. Units per 100 ms.
        a, b, c = inc[-3:]
        estimate = (11*c - 7*b + 2*a) / 6
        tol = np.maximum(1e-7, 1e-3 * np.max(abs(inc), axis=0))
        end = np.where((estimate*c > 0) & (abs(c) > tol),
                       np.clip(estimate, -3*abs(c), 3*abs(c)), 0.)
        yield from interpolate(block, hands, inc, start, end)
        start = end
        hand = hands[-1].copy()


def interpolate(actions, hands, increments, start, end):
    # From sim/demo2/replay.expand with just the two boundary conditions changed.
    velocity = np.zeros((len(hands), 26))
    a, b = increments[:-1], increments[1:]
    # Solve for continuous acceleration between knots, with zero slope
    # at stops and reversals. The only inputs are the recorded endpoints.
    for j in range(26):
        moving = (a[:, j] * b[:, j] > 0) & (
            np.minimum(abs(a[:, j]), abs(b[:, j])) > max(1e-7, 1e-3 * np.max(abs(increments[:, j])))
        )
        system = np.eye(len(hands))
        k = np.flatnonzero(moving) + 1
        system[k, k] = 4
        system[k, k - 1] = system[k, k + 1] = 1
        rhs = np.zeros(len(hands))
        rhs[k] = 3 * (increments[k - 1, j] + increments[k, j])
        rhs[0], rhs[-1] = start[j], end[j]
        slope = np.linalg.solve(system, rhs)
        cap = 3 * np.minimum(abs(a[:, j]), abs(b[:, j]))
        velocity[1:-1, j] = np.clip(slope[1:-1], -cap, cap)
    velocity[0], velocity[-1] = start, end
    t = np.arange(1, 6, dtype=float).reshape(1, 5, 1) / 5
    change = (
        (3 - 2 * t) * t * t * increments[:, None]
        + t * (1 - t) ** 2 * velocity[:-1, None]
        + t * t * (t - 1) * velocity[1:, None]
    )
    commands = np.empty_like(change, dtype=np.float32)
    commands[:, :, :6] = np.diff(change[:, :, :6], axis=1, prepend=0)
    commands[:, :, 6:] = hands[:-1, None] + change[:, :, 6:]
    commands[:, -1, 6:] = actions[:, 6:]
    return commands.reshape(-1, 26)
