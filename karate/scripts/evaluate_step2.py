"""100 seeded trials; full-XML native self contacts match compare/evaluate_cpu.py.

Count a frame if any negative-distance contact joins two non-world bodies;
count unique geom pairs per frame, including the terminal frame.
"""
import step2_runtime
import os
os.environ["MUJOCO_GL"]="egl"
os.environ["LIBGL_ALWAYS_SOFTWARE"]="1"
os.environ["LP_NUM_THREADS"]="2"
# Avoid a Python preexec callback when spawning ffmpeg from a JAX process.
os.environ["IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"]="1"
import argparse,json
import weights_io
from pathlib import Path
import numpy as np
import mujoco
import jax
import jax.numpy as jp
from brax.training.agents.ppo import networks
from brax.training.acme import running_statistics
from train_step2 import factory, layer_sizes
from heian_env import HeianEnv
from step4_recipe import add_env_arguments, env_options
from kime_metric import reference_stop, measure

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint');p.add_argument('--first-checkpoint',help='policy used before the seam; --checkpoint takes over from there');p.add_argument('--video-seed',type=int,default=0);p.add_argument('--trials',type=int,default=100);p.add_argument('--out',default='work/evaluation');p.add_argument('--reference');p.add_argument('--scene');p.add_argument('--policy-hidden-layer-sizes',type=layer_sizes);p.add_argument('--value-hidden-layer-sizes',type=layer_sizes);add_env_arguments(p);p.add_argument("--no-video",action="store_true");p.add_argument("--kime-metric", choices=["v1","v2"], default="v1");p.add_argument("--collision-breakdown", action="store_true");p.add_argument("--trajectory-out");p.add_argument("--reward-breakdown", action="store_true");p.add_argument("--extra-metrics", action="store_true");a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    config_path=Path(a.checkpoint).parent/'config.json' if a.checkpoint else None
    config=json.loads(config_path.read_text()) if config_path and config_path.exists() else {}
    import sys
    explicit={x.split('=')[0] for x in sys.argv[1:] if x.startswith('--')}
    for key in ('posture_weight','hand_position_weight','com_tracking','kime_speed_scale','body_tracking','recipe','pd_mode','stiff_hz','rsi_velocity','start_sampling','kime_hand','kime_torso_weight','kime_weight','kime_window','collision_proxy','reference','scene'):
        flags={'--'+key.replace('_','-')}
        if key in ('rsi_velocity','body_tracking','com_tracking'): flags.add('--no-'+key.replace('_','-'))
        if key in ('reference','scene') and config.get('recipe')!='bm': continue
        if not flags.intersection(explicit) and key in config: setattr(a,key,config[key])
    a.start_bank=None   # always evaluate the whole form from its first frame
    env=HeianEnv(a.reference,a.scene,rsi=False,randomize=True,**env_options(a))
    reset=jax.jit(env.reset);step=jax.jit(env.step)
    policy=None
    if a.checkpoint:
        params=weights_io.load(a.checkpoint)
        config_path=Path(a.checkpoint).parent/'config.json'
        config=json.loads(config_path.read_text()) if config_path.exists() else {}
        sizes={key:getattr(a,key) or config.get(key,(64,64)) for key in ('policy_hidden_layer_sizes','value_hidden_layer_sizes')}
        net=factory(env.observation_size,env.action_size,preprocess_observations_fn=running_statistics.normalize,**sizes)
        policy=jax.jit(networks.make_inference_fn(net)(params,deterministic=True))
    first_policy=policy
    if a.first_checkpoint:
        first_policy=jax.jit(networks.make_inference_fn(net)(weights_io.load(a.first_checkpoint),deterministic=True))
    # Full XML collision geometry is used only for offline CPU evaluation.
    collision_model=mujoco.MjModel.from_xml_path(str(a.scene or step2_runtime.ROOT/'data/unitree_g1/scene.xml'))
    collision_data=mujoco.MjData(collision_model)
    stop = None
    if a.kime_metric == 'v2' or a.collision_breakdown:
        name = Path(a.reference or '').stem
        if 'move1c' in name or 'move1d' in name or 'move1e' in name or 'move1f' in name: metric_hand = 0
        elif 'move2h' in name: metric_hand = 1
        elif 'move12' in name: metric_hand = 0
        else: raise ValueError('v2 requires a move1c or move2h reference')
        stop = reference_stop(np.array(env.pos)[:env.seam, metric_hand])
        second = reference_stop(np.array(env.pos)[:, 1]) if env.kime_hand == 'both' else None   # right punch
        if second is not None and (stop+30 >= env.seam or second+30 >= env.n): raise ValueError('hold too short for v2')
        if stop < 16 or stop+30 >= env.n:
            raise ValueError('Reference cannot cover all fixed v2 windows')
    extra = None
    if a.extra_metrics:
        from step4_extra_metrics import ExtraMetrics
        if not any(s in Path(a.reference or '').stem for s in ('move1c','move1d','move1e','move1f')):
            raise ValueError('extra metrics require move1c')
        extra_stop = reference_stop(np.array(env.pos)[:, 0])
        extra = ExtraMetrics(collision_model, np.array(env.q), extra_stop)
    breakdown = {}
    proxy_clearances = jax.jit(env.proxies.clearances) if a.collision_breakdown else None
    from self_collision import CAPSULES, PAIRS, MARGIN
    proxy_names = {tuple(sorted((env.proxies.capsules[x][0], env.proxies.capsules[y][0]))): i
                   for i, (x,y) in enumerate(env.proxies.pair_indices)}
    reward_sums = {k: 0. for k in env.weights}; reward_frames=0
    trajectories=[]
    rows=[]; video=[]
    for seed in range(a.trials):
        s=reset(jax.random.PRNGKey(seed));errors=[];speed=[];phases=[];collision_frames=0;collision_pairs=0;max_depth=0.;proxy_penalties=[];torso_speeds=[];torque_ratios=[]
        metric_speeds=[]; metric_errors=[]; second_speeds=[]; second_errors=[]
        extra_q=[]; extra_phases=[]
        if extra is not None:
            extra_q.append(np.array(s.pipeline_state.qpos)); extra_phases.append(int(s.info["phase"]))
        for k in range(env.n-1):
            action=jp.zeros(29) if policy is None else (policy if int(s.info['phase'])>=env.seam else first_policy)(s.obs,jax.random.PRNGKey(seed*1000+k))[0]
            old=np.array(s.pipeline_state.xpos[env.ids[env.kime_index]])
            old_torso=np.array(s.pipeline_state.xpos[env.ids[4]])
            if stop is not None:
                old_second = np.array(s.pipeline_state.xpos[env.ids[1]])
                old_metric = np.array(s.pipeline_state.xpos[env.ids[metric_hand]])
            s=step(s,action)
            if a.reward_breakdown:
                for key in reward_sums: reward_sums[key] += float(s.metrics[key])
                reward_frames += 1
            errors.append(float(s.metrics['position_mm']))
            torso_speeds.append(float(np.linalg.norm(np.array(s.pipeline_state.xpos[env.ids[4]])-old_torso)/.02))
            torque_ratios.append(np.abs(np.array(s.pipeline_state.actuator_force))/np.min(np.abs(env.m.actuator_forcerange),axis=1))
            proxy_penalties.append(float(s.metrics['self_collision']))
            speed.append(float(np.linalg.norm(np.array(s.pipeline_state.xpos[env.ids[env.kime_index]])-old)/.02));phases.append(int(s.info['phase']))
            if stop is not None:
                hand = np.array(s.pipeline_state.xpos[env.ids[metric_hand]])
                metric_speeds.append(float(np.linalg.norm(hand-old_metric)/.02))
                metric_errors.append(float(np.linalg.norm(hand-np.array(env.pos)[phases[-1],metric_hand])*1000))
                hand = np.array(s.pipeline_state.xpos[env.ids[1]])
                second_speeds.append(float(np.linalg.norm(hand-old_second)/.02))
                second_errors.append(float(np.linalg.norm(hand-np.array(env.pos)[phases[-1],1])*1000))
            if extra is not None:
                extra_q.append(np.array(s.pipeline_state.qpos)); extra_phases.append(phases[-1])
            if a.trajectory_out: trajectories.append(np.array(s.pipeline_state.qpos))
            collision_data.qpos[:]=np.array(s.pipeline_state.qpos)
            mujoco.mj_forward(collision_model,collision_data)
            contacts=[c for c in collision_data.contact if c.dist<0
                      and collision_model.geom_bodyid[c.geom1]>0
                      and collision_model.geom_bodyid[c.geom2]>0]
            depths=[-c.dist for c in contacts]
            collision_frames+=bool(depths)
            collision_pairs+=len({(int(c.geom1),int(c.geom2)) for c in contacts})
            max_depth=max(max_depth,max(depths,default=0.))
            if a.collision_breakdown and contacts:
                clearances = np.array(proxy_clearances(s.pipeline_state))
                unique = {}
                for c in contacts:
                    pair = tuple(sorted((int(c.geom1), int(c.geom2))))
                    unique[pair] = max(unique.get(pair, 0.), -float(c.dist))
                for pair, depth in unique.items():
                    key = ':'.join(map(str, pair))
                    bodies = [collision_model.body(int(collision_model.geom_bodyid[g])).name for g in pair]
                    proxy = proxy_names.get(tuple(sorted(bodies)))
                    item = breakdown.setdefault(key, dict(geom_ids=list(pair),
                        geom_names=[collision_model.geom(g).name for g in pair], bodies=bodies,
                        frames=0, motion_frames=0, hold_frames=0, first_time_s=phases[-1]*.02,
                        last_time_s=0., max_depth_mm=0., trials=[], phase_counts={}, proxy_pair_index=proxy,
                        proxy_penalty_active_frames=0, proxy_clearance_min_mm=None,
                        proxy_pair_stats={}))
                    item['frames'] += 1
                    frame_key = str(phases[-1])
                    item['phase_counts'][frame_key] = item['phase_counts'].get(frame_key, 0) + 1
                    item['motion_frames' if phases[-1] < stop else 'hold_frames'] += 1
                    item['first_time_s'] = min(item['first_time_s'], phases[-1]*.02)
                    item['last_time_s'] = max(item['last_time_s'], phases[-1]*.02)
                    item['max_depth_mm'] = max(item['max_depth_mm'], depth*1000)
                    if seed not in item['trials']: item['trials'].append(seed)
                    # Also inspect neighbouring proxies: a missing exact body pair
                    # does not by itself establish a geometric coverage gap.
                    for proxy_key, proxy_index in proxy_names.items():
                        value = float(clearances[proxy_index])
                        stats = item['proxy_pair_stats'].setdefault('|'.join(proxy_key),
                            dict(active_frames=0, min_clearance_mm=value*1000,
                                 max_clearance_mm=value*1000))
                        stats['active_frames'] += int(value < MARGIN)
                        stats['min_clearance_mm'] = min(stats['min_clearance_mm'], value*1000)
                        stats['max_clearance_mm'] = max(stats['max_clearance_mm'], value*1000)
                    if proxy is not None:
                        clearance = float(clearances[proxy])
                        item['proxy_penalty_active_frames'] += int(clearance < MARGIN)
                        previous = item['proxy_clearance_min_mm']
                        item['proxy_clearance_min_mm'] = min(previous if previous is not None else float('inf'), clearance*1000)
            if seed==a.video_seed:video.append(np.array(s.pipeline_state.qpos))
            if float(s.done):break
        # Peak during punch's latter half, then reach <=10% within 5 control ticks.
        indices=np.flatnonzero(np.array(phases)>=env.n//2)
        peak=int(indices[np.argmax(np.array(speed)[indices])]) if len(indices) else None
        full=not bool(s.info['fallen']) and int(s.info['phase'])==env.n-1
        stopped=bool(full and peak is not None and speed[peak]>1e-6 and any(v<=.1*speed[peak] for v in speed[peak+1:peak+6]))
        rows.append(dict(seed=seed,fallen=bool(s.info['fallen']),position_mm=float(np.mean(errors)),kime=stopped,length=len(errors),terminal_hand_speed=speed[-1],terminal_torso_speed=torso_speeds[-1],torque_limit_ratio_max=float(np.max(torque_ratios)),torque_saturated_fraction=float(np.mean(np.array(torque_ratios)>=.999)),self_collision_frames=collision_frames,self_collision_pairs=collision_pairs,self_penetration_max_mm=max_depth*1000,self_collision_proxy_mean=float(np.mean(proxy_penalties))))
        if extra is not None:
            rows[-1]["extra_metrics"] = extra.measure(extra_q, extra_phases)
        if stop is not None:
            rows[-1].update(measure(phases, metric_speeds, metric_errors, stop, full))
            rows[-1]['kime_v1'] = stopped
            if second is not None:
                # The first move counts when it is held to the seam, even if the second one falls.
                first = measure(phases, metric_speeds, metric_errors, stop, bool(phases) and phases[-1] >= env.seam)
                punch = measure(phases, second_speeds, second_errors, second, full)
                # Share of second-move frames with the ankle motors at >=95% of their limit.
                late = np.array([t for t, ph in zip(torque_ratios, phases) if ph >= env.seam])
                for key, joint in (('left_ankle_pitch', 4), ('left_ankle_roll', 5), ('right_ankle_pitch', 10), ('right_ankle_roll', 11), ('left_knee', 3)):
                    rows[-1][key+'_at_limit'] = float((late[:, joint] >= .95).mean()) if len(late) else None
                rows[-1]['kime_gedan'] = first['kime_v2']; rows[-1]['kime_oizuki'] = punch['kime_v2']
                rows[-1]['oizuki'] = punch; rows[-1]['reached_seam'] = bool(phases) and phases[-1] >= env.seam
                rows[-1]['kime_v2'] = first['kime_v2'] and punch['kime_v2']
                at = [i for i, p in enumerate(phases) if stop+5 <= p <= stop+30]
                rows[-1]['gedan_fist_error_mm'] = float(np.mean([metric_errors[i] for i in at])) if at else None
                at = [i for i, p in enumerate(phases) if second+5 <= p <= second+30]
                rows[-1]['oizuki_fist_error_mm'] = float(np.mean([second_errors[i] for i in at])) if at else None
            if a.kime_metric == 'v2': rows[-1]['kime'] = rows[-1]['kime_v2']
    result=dict(trials=a.trials,fall_rate=float(np.mean([r['fallen'] for r in rows])),position_mm=float(np.mean([r['position_mm'] for r in rows])),kime_pass_rate=float(np.mean([r['kime'] for r in rows])),rows=rows)
    result['self_collision_frames']=sum(r['self_collision_frames'] for r in rows)
    result['self_collision_frame_rate']=result['self_collision_frames']/sum(r['length'] for r in rows)
    result['self_collision_pairs']=sum(r['self_collision_pairs'] for r in rows)
    result['self_penetration_max_mm']=max(r['self_penetration_max_mm'] for r in rows)
    result['self_collision_proxy_mean']=float(np.mean([r['self_collision_proxy_mean'] for r in rows]))
    result['mean_episode_length']=float(np.mean([r['length'] for r in rows]))
    result['torque_limit_ratio_max']=max(r['torque_limit_ratio_max'] for r in rows)
    result['torque_saturated_fraction']=sum(r['torque_saturated_fraction']*r['length'] for r in rows)/sum(r['length'] for r in rows)
    result['terminal_hand_speed']=float(np.mean([r['terminal_hand_speed'] for r in rows]))
    result['terminal_torso_speed']=float(np.mean([r['terminal_torso_speed'] for r in rows]))
    result['first_run_pass']=result['fall_rate']<=.1 and result['position_mm']<=60
    if a.trajectory_out: np.savez_compressed(a.trajectory_out, qpos=np.array(trajectories))
    if a.reward_breakdown:
        raw = {k: v/reward_frames for k,v in reward_sums.items()}
        weighted = {k: v*env.weights[k] for k,v in raw.items()}
        result['reward_breakdown'] = dict(frames=reward_frames, raw_mean=raw, weighted_mean=weighted,
            kime_fraction_of_positive=weighted['kime']/sum(max(0.,v) for v in weighted.values()),
            kime_fraction_of_net=weighted['kime']/sum(weighted.values()))
    if not a.no_video:
        render_video(env, video, out, result)
    if stop is not None:
        result['kime_metric'] = a.kime_metric
        result['kime_v2_hand'] = 'left' if metric_hand == 0 else 'right'
        result['t_stop_frame'] = stop
        if second is not None:
            result['second_stop_frame'] = second
            for key in ('kime_gedan', 'kime_oizuki', 'reached_seam'): result[key+'_rate'] = float(np.mean([r[key] for r in rows]))
            for key in ('gedan_fist_error_mm', 'oizuki_fist_error_mm', 'left_ankle_pitch_at_limit', 'left_ankle_roll_at_limit', 'right_ankle_pitch_at_limit', 'right_ankle_roll_at_limit', 'left_knee_at_limit'):
                values = [r[key] for r in rows if r[key] is not None]; result[key] = float(np.mean(values)) if values else None
        result['kime_v1_pass_rate'] = float(np.mean([r['kime_v1'] for r in rows]))
        result['kime_v2_pass_rate'] = float(np.mean([r['kime_v2'] for r in rows]))
        for field in ('t_stop','v_peak','stop_min_speed','shake_max_speed','shake_hand_error_mm'):
            values = [r[field] for r in rows if r[field] is not None]
            result[field] = float(np.mean(values)) if values else None
            result[field+'_valid_trials'] = len(values)
    if a.collision_breakdown:
        result['collision_breakdown'] = list(breakdown.values())
        result['collision_time_split'] = 'motion: phase < t_stop; hold: phase >= t_stop'
    if extra is not None:
        summary = {}
        for key in rows[0]['extra_metrics']:
            values = [r['extra_metrics'][key] for r in rows if r['extra_metrics'][key] is not None]
            summary[key] = float(np.mean(values)) if values else None
            summary[key+'_valid_trials'] = len(values)
        result['extra_metrics'] = summary
        result['pd_mode'] = a.pd_mode or a.recipe
        result['stiff_hz'] = a.stiff_hz
    result['recipe']=a.recipe
    result['first_checkpoint']=a.first_checkpoint; result['checkpoint']=a.checkpoint
    result['kime_hand']=env.kime_hand
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))

def render_video(env, video, out, result):
    import imageio.v2 as imageio
    d=mujoco.MjData(env.m);cam=mujoco.MjvCamera();cam.distance=2.8;cam.azimuth=135;cam.elevation=-15
    with mujoco.Renderer(env.m,height=240,width=320) as renderer, imageio.get_writer(str(out/'rollout.mp4'),fps=50,ffmpeg_params=['-threads','1']) as writer:
        from OpenGL import GL
        result['renderer']=GL.glGetString(GL.GL_RENDERER).decode()
        for q in video:
            d.qpos[:]=q;mujoco.mj_forward(env.m,d);cam.lookat[:]=q[:3];renderer.update_scene(d,camera=cam);writer.append_data(renderer.render())
    result['video_frames']=len(video)
if __name__=='__main__': main()
