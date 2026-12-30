"""Runs under the isolated torch installation, one process per GPU."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import av
import numpy as np
import torch
import torch.distributed as dist
import torch.utils.checkpoint

from action4 import FORMAT, SCENES, T, H, STRIDE, STARTS, targets
from policy4 import (BASE_SHA, CAMS, INPUTS, STATE, load_model, normalization, prepare, restore,
                     trainable, training_mode, optimizer, VISION_LAYERS, VISION_RATIO, PEAK_LR)

SEED = 20261220


def rgb(path, index):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        video.seek(round(index/10/stream.time_base), stream=stream)
        for frame in video.decode(stream):
            if frame.time*10 >= index-.01:
                assert abs(frame.time*10-index) < .01
                return frame.to_ndarray(format="rgb24")
    raise ValueError((path, index))


class Dataset:
    def __init__(self, root, kind):
        self.root = root
        manifest = (root / f"smolvla-{kind}.json").read_bytes()
        self.identity = hashlib.sha256(manifest).hexdigest()
        meta = json.loads(manifest)
        assert meta["format"] == FORMAT and meta["storage"] == "increments"
        assert meta["starts"] == list(STARTS)
        assert meta["kind"] == kind == "v5" and not meta["partial"]
        assert tuple(meta["inputs"]) == INPUTS and meta["target"] == "action"
        self.episodes = meta["episodes"]
        self.train, self.val = meta["train"], meta["validation"]
        n = len(self.episodes)
        assert n == 3000 and len(self.train) == 2850 and len(self.val) == 150
        assert sorted(self.train+self.val) == list(range(n))
        assert len({r["seed"] for r in self.episodes}) == 1000
        self.geometry = meta["validation_geometry"]
        assert len(self.geometry) == 50
        for split in (self.train, self.val):
            for j in range(0,len(split),3):
                i = split[j]
                assert split[j:j+3] == [i,i+1,i+2]
                triple = self.episodes[i:i+3]
                assert len({r["seed"] for r in triple}) == 1
                assert (str(triple[0]["seed"]) in self.geometry) == (split is self.val)
                assert [r["task"] for r in triple] == [
                    f"pick up the {c} bean and put it on the plate" for c in ("red","green","white")]
        assert all(r["seed"] not in SCENES and r["task"].strip() for r in self.episodes)
        self.stats = json.loads((root/"norm_stats.json").read_text())
        self.state, self.action = [np.load(root/f"{k}.npy", allow_pickle=False) for k in (STATE, "action")]
        assert self.state.shape == (n, T, 32) and self.action.shape == (n, T, 26)
        assert self.stats[STATE]["count"] == len(self.train)*T
        assert self.stats["action"]["count"] == len(self.train)*sum(min(T-t, H) for t in STARTS)

    def read(self, ep, t):
        item = self.episodes[ep]
        assert 0 <= t < T and set(item["clips"]) == set(CAMS)
        obs = {STATE: self.state[ep, t], "task": item["task"]}
        for cam, (name, start) in item["clips"].items():
            obs[cam] = rgb(self.root/name, start+t)
        return obs, targets(self.action[ep, t:t+H])

    def sample(self, step, batch, rank, world):
        # Stateless sampling makes the next global batch independent of the process count.
        rng = np.random.default_rng([SEED, step])
        episodes = rng.choice(self.train, batch, replace=batch > len(self.train))
        offsets = rng.choice(STARTS, size=batch)
        return [self.read(episodes[i], offsets[i]) for i in range(rank, batch, world)]


def destinations(geometry, last):
    """Project the 2 s translation and yaw to the nominal open-grasp centre, in metres."""
    c, s = np.cos(last[:,5]), np.sin(last[:,5])
    x, y = geometry["offset"]
    return geometry["origin"] + last[:,:2] + np.stack((c*x-s*y, s*x+c*y), axis=1)


def color_scores(groups):
    distances, shifts, errors, correct = [], [], [], []
    for geometry, pred in groups:
        xy = np.asarray(geometry["xy"])
        colors = np.asarray(geometry["colors"])
        assert pred.shape == (3,2) and np.isfinite(pred).all()
        d = np.linalg.norm(pred[:,None,:]-xy[None,:,:],axis=-1)
        correct.extend(colors[d.argmin(1)] == np.arange(3))
        # Any bean of the requested color counts, including duplicate colors.
        slots = np.where(colors[None,:]==np.arange(3)[:,None], d, np.inf).argmin(1)
        distances.extend(d[np.arange(3), slots])
        for a,b in ((0,1),(0,2),(1,2)):
            delta = pred[b]-pred[a]
            shifts.append(np.linalg.norm(delta))
            errors.append(np.linalg.norm(delta-(xy[slots[b]]-xy[slots[a]])))
    target, shift, residual = [1000*np.asarray(x) for x in (distances,shifts,errors)]
    return dict(color_scenes=len(groups), color_pairs=len(shifts),
                color_target_mm=float(target.mean()), color_target_median_mm=float(np.median(target)),
                color_nearest_accuracy=float(np.mean(correct)), color_shift_mm=float(shift.mean()),
                color_shift_median_mm=float(np.median(shift)), color_vector_error_mm=float(residual.mean()),
                color_score_mm=float((target.mean()+residual.mean())/2))


@torch.no_grad()
def validate_colors(model, norm, ds, device, save_by=math.inf):
    model.eval()
    mean, std = norm["action"]
    groups = []
    for start in range(0,len(ds.val),6):
        if time.monotonic() >= save_by:
            return None
        ids = ds.val[start:start+6]
        rows, noises, layouts = [], [], []
        for i in ids[::3]:
            seed = ds.episodes[i]["seed"]
            # Reuse one decoded observation to avoid differences from video compression.
            obs, _ = ds.read(i,0)
            rows.extend(dict(obs, task=ep["task"]) for ep in ds.episodes[i:i+3])
            noise = torch.randn(H, model.config.max_action_dim,
                                generator=torch.Generator().manual_seed(seed))
            noises.extend([noise]*3)
            layouts.append(ds.geometry[str(seed)])
        model.reset()
        x = prepare(model, norm, rows)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type=="cuda"):
            pred = model.predict_action_chunk(x, noise=torch.stack(noises).to(device))
        last = (pred[:,-1].float()*std+mean).cpu().numpy()
        for j,g in enumerate(layouts):
            groups.append((g, destinations(g, last[3*j:3*j+3])))
    return color_scores(groups)


@torch.no_grad()
def validate(model, norm, ds, batch, device, save_by=math.inf):
    # All 140 targets per held-out episode, each scored once. Do not pass targets to predict().
    model.eval()
    mean, std = norm["action"]
    errors = []
    approach = []
    endpoints = []
    for t in range(0, T, STRIDE):
        for j in range(0, len(ds.val), batch):
            if time.monotonic() >= save_by:
                return None
            ids = ds.val[j:j+batch]
            obs, actions = zip(*(ds.read(ep, t) for ep in ids))
            y = torch.from_numpy(np.stack(actions)).to(device)
            model.reset()
            torch.manual_seed(SEED + 1000*t + j)
            x = prepare(model, norm, obs)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                pred = model.predict_action_chunk(x)
            assert pred.shape == (len(ids), H, 26)
            delta = pred[:, :STRIDE].float() - (y[:, :STRIDE]-mean)/std
            if t < 30:
                # Error relative to each observed anchor, not a simulated rollout.
                mm = torch.linalg.vector_norm(delta[:, :, :3]*std[:3], dim=-1)*1000
                approach.append(mm)
                endpoints.append(mm[:, -1])
            errors.append(delta.abs().flatten(0, 1))
    normalized = torch.cat(errors)
    err = normalized * std
    assert err.shape == (len(ds.val)*T, 26) and torch.isfinite(err).all()
    colors = validate_colors(model, norm, ds, device, save_by)
    if colors is None:
        return None
    model.reset()
    training_mode(model)
    return dict(**colors, episodes=len(ds.val), frames=len(err), normalized_mae=normalized.mean().item(),
                approach_mm=torch.cat(approach).mean().item(),
                endpoint_mm=torch.cat(endpoints).mean().item(), xyz_mm=1000*err[:, :3].mean().item(), rotation_rad=err[:, 3:6].mean().item(),
                hand_rad=err[:, 6:].mean().item(), mae_by_dim=err.mean(0).tolist())


def atomic_save(payload, path):
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def log(out, event, **fields):
    line = json.dumps(dict(event=event, **fields), allow_nan=False)
    print(line, flush=True)
    with (out/"metrics.jsonl").open("a") as f:
        print(line, file=f)


def resume_from(src, out, model, opt, scheduler, scaler, run, rank):
    ck = torch.load(src/"latest.pt", map_location="cpu", weights_only=True)
    if ck["run"] != run:
        raise ValueError(f"resume mismatch: {ck['run']} vs {run}")
    restore(model, ck)
    opt.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    scaler.load_state_dict(ck["scaler"])
    if rank == 0:
        if src != out:
            for name in (["metrics.jsonl","best.pt"] if ck["best_step"] else ["metrics.jsonl"]):
                shutil.copyfile(src/name, out/name)
        if ck["best_step"]:
            best = torch.load(out/"best.pt", map_location="cpu", weights_only=True, mmap=True)
            assert best["run"] == run and best["step"] == ck["best_step"] and best["best"] == ck["best"]
    return ck["step"], ck["best"], ck["best_step"], ck["pending_validation"]


def update(model, wrapped, norm, samples, opt, scaler, device, step, rank):
    obs, actions = zip(*samples)
    x = prepare(model, norm, obs)
    mean, std = norm["action"]
    pad = np.arange(H)[None, :] >= np.array([len(a) for a in actions])[:, None]
    padded = np.stack([np.pad(a, ((0, H-len(a)), (0, 0)), mode="edge") for a in actions])
    x["action"] = (torch.from_numpy(padded).to(device)-mean)/std
    x["action_is_pad"] = torch.from_numpy(pad).to(device)
    assert x["action"].shape[1:] == (H, 26) and "observation.teacher_state" not in x
    params = list(trainable(model).values())
    for attempt in range(7):
        # Reproduce flow noise and time on resume, independent of earlier validation calls.
        torch.manual_seed(SEED + 2*step + rank)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss, _ = wrapped(x)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss at {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad = torch.nn.utils.clip_grad_norm_(params, model.config.optimizer_grad_clip_norm)
        if torch.isfinite(grad):
            if step == 0:
                assert all(p.grad is not None for p in params)
                assert any(p.grad.abs().max().item() > 0 for k, p in trainable(model).items()
                           if ".vision_model.encoder." in k)
            scaler.step(opt)
            scaler.update()
            return loss.detach(), grad.item(), attempt
        if not scaler.is_enabled():
            break
        scaler.update(new_scale=scaler.get_scale()/2)
    raise FloatingPointError(f"gradient at {step}")


def train(model, ds, cfg, out, src, deadline, device, rank=0, world=1):
    batch, total = cfg["batch"], cfg["steps"]
    assert batch % world == 0 and total > 0 and cfg["every"] > 0
    run = dict(dataset=ds.identity, kind=cfg["data"], batch=batch, steps=total, seed=SEED, base_sha=BASE_SHA,
               format=FORMAT, vision_layers=VISION_LAYERS, lr=PEAK_LR, vision_ratio=VISION_RATIO,
               best_metric=cfg["best_metric"])
    assert run["best_metric"] in {"color_score_mm","color_target_mm","color_vector_error_mm","approach_mm"}
    norm = normalization(ds.stats, device)
    opt = optimizer(model)
    sched = model.config.get_scheduler_preset().build(opt, num_training_steps=total)
    amp = torch.amp.GradScaler(device.type, enabled=device.type == "cuda", init_scale=128.)
    step, best, best_step, pending = 0, math.inf, 0, False
    if src is not None:
        step, best, best_step, pending = resume_from(src, out, model, opt, sched, amp, run, rank)
        if step > total or (step == total and not pending):
            raise ValueError("this run is already complete")
    training_mode(model)
    wrapped = model
    if world > 1:
        wrapped = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[rank] if device.type == "cuda" else None, broadcast_buffers=False,
            gradient_as_bucket_view=True)
    if rank == 0:
        log(out, "start", step=step, world=world, run=run, device=str(device),
            learning_rate=opt.param_groups[0]["lr"], trainable=sum(p.numel() for p in trainable(model).values()))

    def checkpoint():
        nonlocal best, best_step, pending
        started = time.monotonic()
        if rank == 0:
            opt.zero_grad(set_to_none=True)
            metrics = validate(model, norm, ds, min(8, batch), device, cfg.get("save_by", math.inf))
            pending = metrics is None
            improved = metrics is not None and metrics[run["best_metric"]] < best
            if improved:
                best, best_step = metrics[run["best_metric"]], step
            payload = dict(run=run, kind=cfg["data"], step=step, best=best, best_step=best_step,
                           base_sha=BASE_SHA, stats=ds.stats,
                           weights={k: p.detach().cpu() for k, p in trainable(model).items()})
            if improved:
                atomic_save(payload, out/"best.pt")
            atomic_save(dict(payload, optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                             scaler=amp.state_dict(), pending_validation=pending), out/"latest.pt")
            if metrics is None:
                log(out, "validation_interrupted", step=step, best_step=best_step)
            else:
                log(out, "validation", step=step, best_step=best_step, best=best,
                    validation_save_s=time.monotonic()-started, **metrics)
            del payload
        # Rank zero decides after validation and atomic saves. Resume unfinished
        # validation before another update, even if all training steps were done.
        stop = torch.tensor(int(pending or time.monotonic() >= deadline), device=device)
        if world > 1:
            dist.broadcast(stop, src=0)
        return bool(stop)

    if pending:
        should_stop = checkpoint()
        if step == total or should_stop:
            if rank == 0:
                log(out, "complete" if step == total and not pending else "time_limit",
                    step=step, best_step=best_step)
            return step
    last_saved = step
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ds.sample, step, batch, rank, world)
        started = time.monotonic()
        accumulated = 0
        while step < total:
            samples = future.result()
            if step+1 < total:
                future = pool.submit(ds.sample, step+1, batch, rank, world)
            lr = opt.param_groups[0]["lr"]
            loss, grad, retries = update(model, wrapped, norm, samples, opt, amp, device, step, rank)
            sched.step()
            step += 1
            accumulated += 1
            if world > 1:
                dist.all_reduce(loss)
                loss /= world
            # Synchronize stop decisions so all ranks enter validation at the same update.
            stop = torch.tensor(int(time.monotonic() >= deadline), device=device)
            if world > 1:
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            final = step == total or bool(stop)
            check = step % cfg["every"] == 0 or final
            if step == 1 or step % 50 == 0 or check:
                if rank == 0:
                    log(out, "train", step=step, loss=loss.item(), lr=lr, vision_lr=lr*VISION_RATIO,
                        grad=grad, retries=retries,
                        peak_alloc_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else 0,
                        peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type=="cuda" else 0,
                        scale=amp.get_scale(), seconds_per_step=(time.monotonic()-started)/accumulated)
                started, accumulated = time.monotonic(), 0
            if check:
                should_stop = checkpoint()
                last_saved = step
                started = time.monotonic()
                if final or should_stop:
                    break
    assert last_saved == step
    if rank == 0:
        log(out, "complete" if step == total and not pending else "time_limit", step=step, best_step=best_step)
    return step


def main():
    cfg = json.loads(Path("config.json").read_text())
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    print(rank, torch.cuda.get_device_name(rank), torch.__version__, flush=True)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        ds = Dataset(Path("data"), cfg["data"])
        model = load_model(Path.cwd(), device)
        train(model, ds, cfg, Path(cfg["out"]), Path(sys.argv[1]) if sys.argv[1] else None,
              cfg["deadline"], device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
