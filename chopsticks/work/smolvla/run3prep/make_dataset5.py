"""Build the flat run3 dataset from the ten complete locally verified shards."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from action4 import FORMAT, H, SCENES, STARTS, T, targets
from policy4 import CAMS, STATE, INPUTS
from view5 import ChopsticksEnv
from home_env import COLORS, rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/"demo5"
OUT = HERE.parent/"dataset-v5"
SLUG = "chopsticks-smolvla-v5"
N = 300
META = dict(id=f"USER/{SLUG}", title=SLUG, licenses=[{"name": "other"}],
            description="Private v5 chopsticks training data.")
pa.set_cpu_count(1)
pa.set_io_thread_count(1)


def audit():
    prod = ROOT/"prod"
    fail = prod/"fail.txt"
    print("fail.txt", fail.read_text() if fail.exists() else "absent")
    assert not fail.exists() or not fail.read_text().strip()
    assert len(list(prod.glob("verify-*.log"))) == 10
    total = Counter()
    for i in range(10):
        folder = ROOT/f"shard-{i:02}"
        lines = (prod/f"verify-{i}.log").read_text().splitlines()
        result = ast.literal_eval(lines[-1])
        assert result == json.loads((folder/"readback.json").read_text())
        assert [int(l.split()[2]) for l in lines if l.startswith(f"readback {folder.name} ")] == list(range(10,301,10))
        assert result["rows"] == result["frames_per_view"] == N*T and result["changed"] == 16*N
        summary = json.loads((folder/"summary.json").read_text())
        info = json.loads((folder/"dataset/meta/info.json").read_text())
        assert summary["episodes"] == N
        assert summary["splits"] == info["splits"] == {"train":"0:285", "validation":"285:300"}
        records = [json.loads(s) for s in (folder/"episodes.jsonl").read_text().splitlines()]
        assert len(records) == N
        start = 61_000_000 + 100*i
        seeds = sorted(range(start, start+100), key=lambda s:s%20 == 19)
        for j,r in enumerate(records):
            seed = seeds[j//3]
            assert r["seed"] == seed and r["color"] == COLORS[j%3] and seed not in SCENES
            assert r["split"] == ("validation" if seed%20 == 19 else "train")
            assert r["success"] and r["mode"] == "dart" and r["steps"] == 700
            assert all(r[k] == records[j-j%3][k] for k in ("scene","rgb"))
        counts = Counter(r["split"] for r in records)
        counts.update(layouts=len(seeds), episodes=N, rows=result["rows"], frames_per_view=result["frames_per_view"],
                      changed=result["changed"], failed_attempts=sum(len(r["failed"]) for r in records))
        print(folder.name, dict(counts))
        total.update(counts)
    print("total", dict(total))


def parquet(path, columns):
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    return pa.concat_tables([pq.ParquetFile(p).read(columns=columns, use_threads=False) for p in files])


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_shard(folder, dest, shard, episodes, arrays):
    src = folder / "dataset"
    info = json.loads((src / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["fps"] == 10
    assert (info["total_episodes"], info["total_frames"]) == (N, N*T)
    log = [json.loads(line) for line in (folder/"episodes.jsonl").read_text().splitlines()]
    tasks = {r["task_index"]: r["task"] for r in parquet(src/"meta/tasks.parquet", ["task_index", "task"]).to_pylist()}
    cols = ["episode_index", "length", "tasks", "dataset_from_index", "dataset_to_index"]
    cols += [f"videos/{cam}/{k}" for cam in CAMS for k in
             ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    meta = parquet(src/"meta/episodes", cols).to_pylist()
    assert len(log) == len(meta) == N
    data = parquet(src/"data", ["index", "episode_index", "frame_index", "task_index", *arrays])
    assert "observation.teacher_state" not in data.column_names and "action.executed" not in data.column_names
    idx = np.arange(N*T)
    for key, ref in (("index", idx), ("episode_index", idx//T), ("frame_index", idx%T)):
        np.testing.assert_array_equal(data[key].to_numpy(), ref)
    for key, target in arrays.items():
        col = data[key].combine_chunks()
        assert col.type.list_size == target.shape[-1] and not col.null_count
        block = col.values.to_numpy().reshape(N, T, -1)
        assert block.dtype == np.float32 and np.isfinite(block).all()
        target[shard*N:(shard+1)*N] = block

    ids = data["task_index"].to_numpy().reshape(N, T)
    ends = {}
    for j, (ep, record) in enumerate(zip(meta, log, strict=True)):
        assert ep["episode_index"] == j and ep["length"] == T
        assert (ep["dataset_from_index"], ep["dataset_to_index"]) == (j*T, (j+1)*T)
        assert record["success"] and record["steps"] == 700
        assert (ids[j] == ids[j, 0]).all()
        task = tasks[ids[j, 0]]
        assert ep["tasks"] == [task] and task == f"pick up the {record['color']} bean and put it on the plate"
        clips = {}
        for cam in CAMS:
            prefix = f"videos/{cam}/"
            ci, fi = ep[prefix+"chunk_index"], ep[prefix+"file_index"]
            file = src / info["video_path"].format(video_key=cam, chunk_index=ci, file_index=fi)
            name = f"s{shard}-{cam.split('.')[-1]}-{ci}-{fi}.mp4"
            if name not in ends:
                shutil.copyfile(file, dest/name)
            start = round(ep[prefix+"from_timestamp"]*10)
            assert start == ends.get(name, 0) and abs(ep[prefix+"to_timestamp"]*10-start-T) < 1e-3
            ends[name] = start + T
            clips[cam] = [name, start]
        episodes.append(dict(task=task, seed=record["seed"], clips=clips))
    for name, frames in ends.items():
        with av.open(str(dest/name)) as video:
            s = video.streams.video[0]
            assert (s.width, s.height, s.average_rate, s.frames) == (224, 224, 10, frames)


def statistics(state, action, train):
    # Match the sampling multiplicities. A row beyond the end is masked
    # for the loss and contributes neither mean nor variance.
    fit = state[train].reshape(-1, 32).astype(np.float64)
    stats = {STATE: dict(mean=fit.mean(0).tolist(), std=fit.std(0).tolist(), count=len(fit))}
    total = np.zeros(26)
    squares = np.zeros(26)
    n = 0
    # Center first to retain precision on nearly constant finger dimensions.
    center = action[train[0], 0].astype(np.float64)
    for start, weight in Counter(STARTS).items():
        block = targets(action[train, start:start+H]).reshape(-1, 26) - center
        total += weight*block.sum(0)
        squares += weight*(block**2).sum(0)
        n += len(block)*weight
    mean = total/n
    std = np.sqrt(np.maximum(0., squares/n-mean**2))
    stats["action"] = dict(mean=(mean+center).tolist(), std=std.tolist(), count=n)
    return stats


def scoring_geometry(episodes, state, val):
    # Invert the open-hand hover target at t=2 s in demo3/teacher.py
    # and demo4/home_env.py. Only held-out layouts, never passed to prepare().
    result = {}
    for i in val[::3]:
        seed = episodes[i]["seed"]
        env = ChopsticksEnv(count=int(np.random.default_rng(seed).integers(3,7)))
        env.pixels = False
        try:
            env.reset(seed=seed, options={"instruction": episodes[i]["task"]})
            for j in range(i,i+3):
                np.testing.assert_array_equal(env.observe()["qpos"], state[j,0])
            g = env.opening - .04
            approach = np.array([env.x+3*g, env.y-1.08*g])*.001
            offset = rotation(env.home_yaw)[:2,:2] @ (env.offset[:2]-approach)
            result[str(seed)] = dict(origin=env.start[:2].tolist(), offset=offset.tolist(),
                                     xy=env.data.xpos[env.ids,:2].tolist(), colors=env.colors.tolist())
        finally:
            env.close()
    assert len(result) == 50
    return result


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack():
    if OUT.exists():
        raise FileExistsError(OUT)
    audit()
    episodes = []
    arrays = {k: np.empty((10*N,T,d), np.float32) for k,d in ((STATE,32),("action",26))}
    with tempfile.TemporaryDirectory(dir=HERE/"tmp") as tmp:
        dest = Path(tmp)
        for i in range(10):
            read_shard(ROOT/f"shard-{i:02}", dest, i, episodes, arrays)
            print("packed", len(episodes))
        assert not np.any(arrays["action"][...,3:5])
        train = [i for i in range(10*N) if i%N < 285]
        val = [i for i in range(10*N) if i%N >= 285]
        for key,array in arrays.items():
            np.save(dest/f"{key}.npy", array, allow_pickle=False)
        write_json(dest/"norm_stats.json", statistics(arrays[STATE],arrays["action"],train))
        hashes = {p.name:digest(p) for p in sorted(dest.iterdir())}
        write_json(dest/"smolvla-v5.json", dict(kind="v5", partial=False, episodes=episodes,
                   shards=list(range(10)), train=train, validation=val, sha256=hashes,
                   inputs=list(INPUTS), target="action", storage="increments", format=FORMAT,
                   starts=list(STARTS), validation_geometry=scoring_geometry(episodes, arrays[STATE], val)))
        write_json(dest/"dataset-metadata.json", META)
        dest.rename(OUT)
    print(OUT.name, len(train), len(val), sum(p.stat().st_size for p in OUT.iterdir()), "bytes")


if __name__ == "__main__":
    pack()
