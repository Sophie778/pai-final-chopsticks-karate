"""Paired v5 evaluation. --replan is in 100 ms rows, not simulator steps."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import av
import mujoco as mj
import numpy as np

PREP = Path(__file__).resolve().parent
HERE = PREP.parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(PREP), str(ROOT/"sim/demo5"), str(ROOT/"sim/demo4"), str(ROOT/"work/demo2/replay")]
from color_env import nearest
from view5 import ChopsticksEnv
from home_env import COLORS, instruction
from join import interpolate
from action4 import FORMAT, H, T, SCENES, STRIDE, increments
from policy4 import CAMS, STATE, check_obs, load_cpu, normalization, prepare

MODES = ("instruction", "empty", "nearest")


class BlindTeacher(ChopsticksEnv):
    def reset_task(self, options):
        super().reset_task(options)
        # Retain the original matches for scoring. Change pick BEFORE reachability,
        # orientation, anchor, and DART feedback are initialized by HomeEnv.reset.
        xy = self.data.xpos[self.ids, :2]
        self.target = nearest(xy, self.midpoint()[:2], np.ones(len(xy), bool))
        self.pick_xy = xy[self.target].copy()


def predictor(path):
    import torch
    torch.set_num_threads(1)
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if ck["kind"] != "v5" or ck["run"]["format"] != FORMAT:
        raise ValueError("expected a v5 chunk-relative checkpoint")
    manifest = (HERE/"dataset-v5/smolvla-v5.json").read_bytes()
    assert ck["run"]["dataset"] == hashlib.sha256(manifest).hexdigest()
    model = load_cpu(ROOT/"work/train_smoke", ck)
    model.eval()
    norm = normalization(ck["stats"], "cpu")
    mean, std = norm["action"]

    @torch.inference_mode()
    def predict(obs):
        model.reset()
        chunk = model.predict_action_chunk(prepare(model, norm, [obs]))
        return (chunk[0].float()*std + mean).numpy()

    return ck["step"], predict


def dummy(obs):
    return np.tile(np.r_[np.zeros(6, np.float32), obs[STATE][7:27]], (H, 1))


def commands(env, predict, task, replan, calls):
    # Like joined(), carry the derivative across 1 s blocks. Split earlier
    # at replan boundaries, never interpolate across an unobserved boundary.
    slope = np.zeros(26)
    hand = env.hand_goal.copy()
    history = np.zeros((3, 26))
    for i in range(0, T, replan):
        assert env.steps == i*5
        images = env.render()
        obs = {key: images[key.split(".")[-1]] for key in CAMS}
        obs.update({STATE: env.observe()["qpos"], "task": task})
        check_obs(obs)
        chunk = predict(obs)
        calls.append(i)
        if chunk.shape != (H, 26) or not np.isfinite(chunk).all():
            raise ValueError("invalid model output")
        rows = increments(chunk[:min(replan, T-i)])
        for j in range(0, len(rows), STRIDE):
            block = rows[j:j+STRIDE].astype(np.float64)
            hands = np.vstack((hand, block[:, 6:]))
            inc = np.column_stack((block[:, :6], np.diff(hands, axis=0)))
            history = np.vstack((history, inc))[-3:]
            a, b, c = history
            estimate = (11*c - 7*b + 2*a)/6
            tol = np.maximum(1e-7, 1e-3*np.max(abs(inc), axis=0))
            end = np.where((estimate*c > 0) & (abs(c) > tol),
                           np.clip(estimate, -3*abs(c), 3*abs(c)), 0.)
            yield from interpolate(block, hands, inc, slope, end)
            slope, hand = end, hands[-1].copy()


def save_video(path, env, poses):
    # Render the selected trace only, after scoring, without a second policy call.
    with av.open(str(path), "w") as file:
        stream = file.add_stream("libx264", rate=10)
        stream.width, stream.height = 448, 224
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 1
        for q in poses:
            env.data.qpos[:] = q
            mj.mj_forward(env.model, env.data)
            images = env.render()
            frame = np.concatenate([images["overview"], images["wrist"]], axis=1)
            file.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        file.mux(stream.encode())


def record_beans(beans, xyz, seconds):
    # Same 50 Hz positions and thresholds as color_env.task_status().
    for bean, pos in zip(beans, xyz, strict=True):
        z = float(pos[2])
        bean["max_z_m"] = max(bean["max_z_m"], z)
        if z > .550 and bean["first_lift_s"] is None:
            bean["first_lift_s"] = seconds
        on = bool(np.linalg.norm(pos[:2]-[.038,0]) < .018 and abs(z-.50325) < .004)
        if on and not bean["on_plate"]:
            lifted = bean["first_lift_s"] is not None
            bean["entries"].append(dict(time_s=seconds, kind="lifted_then_entered" if lifted
                                        else "entered_without_lift"))
        bean["on_plate"] = on


def new_beans(env):
    beans = [dict(slot=j, color=COLORS[c], max_z_m=float("-inf"), first_lift_s=None,
                  entries=[], on_plate=False) for j,c in enumerate(env.colors)]
    record_beans(beans, env.data.xpos[env.ids], 0.)
    return beans


def rollout(mode, seed, color, predict, replan, out, videos):
    cls = BlindTeacher if mode == "nearest" else ChopsticksEnv
    env = cls(count=int(np.random.default_rng(seed).integers(3, 7)))
    env.pixels = False
    row = dict(seed=seed, color=color, mode=mode, calls=[], success=False, steps=0,
               task=instruction(color) if mode == "instruction" else "", selected=None, scene=None, beans=[], failure_reason="")
    try:
        try:
            env.reset(seed=seed, options={"instruction": instruction(color)})
        except RuntimeError as exc:
            if not str(exc).startswith("IK "):
                raise
            return dict(row, failure_reason="initial_ik")
        assert env.dt == .02 and env.robot_nq == 32 and env.max_steps == 5*T
        np.testing.assert_allclose(env.model.camera("overview").pos, [.004,-.190,.603])
        assert env.model.cam_fovy[env.model.camera("overview").id] == 47
        row["beans"] = new_beans(env)
        row["scene"] = hashlib.sha256(b"".join(x.tobytes() for x in
            (env.data.qpos, env.colors, env.model.cam_pos, env.model.cam_quat, env.model.cam_fovy, env.model.geom_rgba))).hexdigest()
        if mode == "nearest":
            row["selected"] = int(env.target)
            stream = (env.teacher() for _ in range(T*5))
        else:
            stream = commands(env, predict, row["task"], replan, row["calls"])
        poses = []
        for command in stream:
            if env.steps % 5 == 0:
                poses.append(env.data.qpos.copy())
            _, _, term, trunc, info = env.step(command)
            row["steps"] = env.steps
            if any(w.number for w in env.data.warning) or not np.isfinite(env.data.qpos).all():
                row.update(failure_reason="simulation_error")
                break
            record_beans(row["beans"], env.data.xpos[env.ids], env.steps*env.dt)
            if term or trunc:
                row.update(success=bool(info["success"]), failure_reason=info["failure_reason"]
                           or ("timeout" if trunc else ""))
                break
        else:
            raise RuntimeError("episode did not terminate")
        # Nearest runs last and supplies explicitly attributed examples only
        # when the instructed policy has no success (or no failure).
        label = "empty" if mode == "empty" else ("success" if row["success"] else "failure")
        if label not in videos:
            save_video(out/f"{label}.mp4", env, poses)
            videos[label] = dict(mode=mode, seed=seed, color=color, success=row["success"], frames=len(poses))
        return row
    finally:
        env.close()


def summarize(rows, official):
    counts = {}
    for mode in MODES:
        part = [r for r in rows if r["mode"] == mode]
        counts[mode] = dict(n=len(part), success=sum(r["success"] for r in part),
                            by_color={c: sum(r["success"] for r in part if r["color"] == c) for c in COLORS},
                            failures=dict(Counter(r["failure_reason"] for r in part if not r["success"])))
    n = counts["instruction"]["n"]
    win = counts["instruction"]["success"]
    gap = win-counts["empty"]["success"]
    complete = all(v["n"] == 60 for v in counts.values())
    passed = win >= 42 and gap >= 12 if official and complete else None
    return dict(counts=counts, gap_pp=100*gap/n if n and counts["empty"]["n"] == n else None, passed=passed)


def report(out, rows, meta):
    summary = summarize(rows, not meta["dummy"])
    result = dict(**meta, **summary, rows=rows, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    tmp = out/"results.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    tmp.replace(out/"results.json")
    with (out/"results.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        for row in rows:
            table.writerow(dict(row, beans=json.dumps(row["beans"], allow_nan=False)))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dummy", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    p.add_argument("--scenes", type=int, choices=range(1, 21), default=20)
    p.add_argument("--replan", type=int, choices=range(1, H+1), default=STRIDE)
    p.add_argument("--name", help="fresh directory under work/smolvla")
    args = p.parse_args()
    name = args.name or ("eval5-dummy" if args.dummy else "eval5-run3")
    if Path(name).name != name or name in ("", ".", ".."):
        p.error("invalid directory name")
    meta = json.loads((HERE/"dataset-v5/smolvla-v5.json").read_text())
    assert not set(SCENES).intersection(r["seed"] for r in meta["episodes"])
    out = HERE/name
    out.mkdir()
    step, predict = (0, dummy) if args.dummy else predictor(args.checkpoint)
    meta = dict(dummy=args.dummy, step=step, replan=args.replan, scenes=args.scenes,
                checkpoint=args.checkpoint.name if args.checkpoint else None, videos={})
    rows, layouts, picks = [], {}, {}
    for mode in MODES:
        for seed in SCENES[:args.scenes]:
            for color in COLORS:
                if not args.dummy and mode != "nearest":
                    import torch
                    torch.manual_seed(seed)
                row = rollout(mode, seed, color, predict, args.replan, out, meta["videos"])
                assert row["scene"] == layouts.setdefault(seed, row["scene"])
                if mode == "nearest":
                    assert row["selected"] == picks.setdefault(seed, row["selected"])
                rows.append(row)
                summary = report(out, rows, meta)
                print(len(rows), mode, seed, color, row["steps"], row["failure_reason"] or "success", flush=True)
    print("mode          success  red green white  failures")
    for mode, v in summary["counts"].items():
        print(f"{mode:12} {v['success']:3}/{v['n']:<3}", *v["by_color"].values(), v["failures"])
    print("gap (pp)", summary["gap_pp"], "pass", summary["passed"], "videos", meta["videos"], out)


if __name__ == "__main__":
    main()
