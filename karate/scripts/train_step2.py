"""Small CPU PPO and Kaggle entry point. Checkpoints contain trusted local parameters."""
import step2_runtime
import weights_io
import argparse,functools,json,time,math
from pathlib import Path
import jax
import jax.numpy as jp
from brax.envs.wrappers import training as wrappers
from brax.training.agents.ppo import train as ppo, networks
from heian_env import HeianEnv
from step4_recipe import PPO_BM, add_env_arguments, env_options
from check_stop_line import decision
import brax_compat
brax_compat.install(ppo)

class PhaseReset(wrappers.AutoResetWrapper):
    def reset(self,rng):
        s=super().reset(rng)
        s.info['first_tracking']={k:s.info[k] for k in ('phase','previous','mass','friction','fallen')}
        return s
    def step(self,s,a):
        s=super().step(s,a)
        for k,v in s.info['first_tracking'].items():
            mask=s.done.reshape(s.done.shape+(1,)*(v.ndim-s.done.ndim))
            s.info[k]=jp.where(mask,v,s.info[k])
        return s

class FreshReset(wrappers.Wrapper):
    """Resample each episode; share a failure EMA across this device's environments.

    The terminal reward/done/metrics are retained for PPO and EvalWrapper.
    Only the next observation, physics and tracking info come from reset.
    """
    def __init__(self, env, raw):
        super().__init__(env)
        self.raw = raw

    def reset(self, rng):
        keys = jax.vmap(lambda k: jax.random.split(k, 2))(rng)
        s = self.env.reset(keys[:, 0])
        s.info['reset_rng'] = keys[:, 1]
        s.info['failure_ema'] = jp.zeros((rng.shape[0], self.raw.num_bins))
        s.info['start_counts'] = jp.stack([~s.info['start_motion'], s.info['start_motion']], axis=-1).astype(jp.int32)
        return s

    def step(self, s, a):
        s.info['steps'] = jp.where(s.done, 0, s.info['steps'])
        s = self.env.step(s.replace(done=jp.zeros_like(s.done)), a)
        # Failures are attributed to the failure time, rather than start time.
        bins = jp.minimum(s.info['phase']//50, self.raw.num_bins-1)
        failures = jp.sum(jax.nn.one_hot(bins, self.raw.num_bins)*s.info['fallen'][:, None], axis=0)
        ema = s.info['failure_ema'][0]
        ema = jp.where(jp.any(s.done), .99*ema+.01*failures, ema)
        keys = jax.vmap(lambda k: jax.random.split(k, 2))(s.info['reset_rng'])
        s.info['reset_rng'] = keys[:, 1]
        s.info['failure_ema'] = jp.broadcast_to(ema, s.info['failure_ema'].shape)
        def restart(state):
            fresh = jax.vmap(lambda k: self.raw.reset(k, ema))(keys[:, 0])
            def select(new, old):
                mask = state.done.reshape(state.done.shape+(1,)*(old.ndim-state.done.ndim))
                return jp.where(mask, new, old)
            pipeline = jax.tree.map(select, fresh.pipeline_state, state.pipeline_state)
            obs = select(fresh.obs, state.obs)
            for k in fresh.info:
                state.info[k] = select(fresh.info[k], state.info[k])
            counts = jp.stack([~fresh.info['start_motion'], fresh.info['start_motion']], axis=-1)
            state.info['start_counts'] += counts.astype(jp.int32)*state.done[:, None].astype(jp.int32)
            return state.replace(pipeline_state=pipeline, obs=obs)
        return jax.lax.cond(jp.any(s.done), restart, lambda state: state, s)


def wrap(env,episode_length,action_repeat,randomization_fn=None):
    episode = wrappers.EpisodeWrapper(wrappers.VmapWrapper(env),episode_length,action_repeat)
    if env.recipe == 'bm' or env.start_sampling == 'adaptive':
        return FreshReset(episode, env)
    return PhaseReset(episode)

def factory(obs,action,preprocess_observations_fn=None,policy_hidden_layer_sizes=(64,64),value_hidden_layer_sizes=(64,64),**kwargs):
    return networks.make_ppo_networks(obs,action,preprocess_observations_fn=preprocess_observations_fn,policy_hidden_layer_sizes=policy_hidden_layer_sizes,value_hidden_layer_sizes=value_hidden_layer_sizes,**kwargs)

def layer_sizes(value):
    try:
        sizes=tuple(int(x) for x in value.split(','))
        if not sizes or min(sizes)<1: raise ValueError()
        return sizes
    except ValueError:
        raise argparse.ArgumentTypeError('use positive comma-separated layer sizes')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=200000); p.add_argument('--envs',type=int,default=1); p.add_argument('--seconds',type=float,default=21600); p.add_argument('--mode',choices=['smoke','speed','production'],default='smoke'); p.add_argument('--reference');p.add_argument('--scene');p.add_argument('--out',default='work/ppo');p.add_argument('--restore');p.add_argument('--evals',type=int,default=5);p.add_argument('--seed',type=int,default=42);p.add_argument('--eval-envs',type=int,default=0,help='0 = same as --envs (default)');p.add_argument('--speed-chunk',type=int,default=256,help='speed mode: epoch = envs*chunk steps (smaller = more frequent SPEED lines)')
    p.add_argument('--unroll-length',type=int,default=8)
    p.add_argument('--batch-size',type=int,help='sequences per minibatch; default: envs (bm: envs / minibatches)')
    p.add_argument('--num-minibatches',type=int,default=1)
    p.add_argument('--num-updates-per-batch',type=int,default=2)
    p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--entropy-cost',type=float,default=1e-4)
    p.add_argument('--discounting',type=float,default=.9)
    p.add_argument('--reward-scaling',type=float,default=1.)
    p.add_argument('--policy-hidden-layer-sizes',type=layer_sizes,default=(64,64))
    p.add_argument('--value-hidden-layer-sizes',type=layer_sizes,default=(64,64))
    p.add_argument('--move1-guards',action='store_true',help='production only: speed and one-time growth gates')
    p.add_argument('--speed-stop-sps',type=float,default=1500.)
    p.add_argument('--growth-check-steps',type=int,default=20000000)
    p.add_argument('--growth-min-length',type=float,default=78.85)
    p.add_argument('--disable-stop-line',action='store_true',help='disable the two-move 50M gate')
    p.add_argument('--baseline-check-after',type=float,help='one-shot step-zero length comparison after this many wall seconds')
    p.add_argument('--baseline-margin',type=float,default=0.,help='stop only when shorter than step zero by more than this many steps')
    p.add_argument('--growth-check-after',type=float,help='second one-shot check: seconds after launch')
    p.add_argument('--growth-min-gain',type=float,default=0.,help='steps the evaluation must have gained over step zero by then')
    p.add_argument('--run-start-monotonic',type=float,help='optional launcher start, including setup, for baseline comparison')
    add_env_arguments(p)
    p.add_argument('--learning-rate-schedule', choices=['fixed','adaptive_kl'])
    # Suppress recipe defaults only when the corresponding CLI flag is explicit.
    import sys
    a=p.parse_args()
    explicit={x.split('=')[0] for x in sys.argv[1:] if x.startswith('--')}
    if a.recipe == 'bm':
        for key,value in PPO_BM.items():
            if '--'+key.replace('_','-') not in explicit: setattr(a,key,value)
    a.learning_rate_schedule = a.learning_rate_schedule or 'fixed'

    if a.baseline_check_after is not None:
        if not math.isfinite(a.baseline_check_after) or a.baseline_check_after < 0 or a.mode != 'production' or a.evals < 2:
            p.error('baseline check requires production, evals >= 2 and a finite nonnegative time')
    if a.run_start_monotonic is not None and (not math.isfinite(a.run_start_monotonic) or a.run_start_monotonic > time.monotonic()):
        p.error('run start must be a finite monotonic timestamp in the past')

    if a.move1_guards and a.mode!='production':p.error('--move1-guards requires production mode')
    if not math.isfinite(a.speed_stop_sps) or a.speed_stop_sps<0 or a.growth_check_steps<1 or not math.isfinite(a.growth_min_length):p.error('invalid guard threshold')
    if a.batch_size is None:a.batch_size=max(1,a.envs//a.num_minibatches) if a.recipe=='bm' else a.envs
    if min(a.envs,a.unroll_length,a.batch_size,a.num_minibatches,a.num_updates_per_batch)<1:
        p.error('environment and batch dimensions must be positive')
    if a.batch_size*a.num_minibatches % a.envs:
        p.error('batch_size * num_minibatches must be divisible by envs')
    if not math.isfinite(a.learning_rate) or a.learning_rate<=0 or not 0<=a.discounting<=1 or not math.isfinite(a.entropy_cost) or a.entropy_cost<0 or not math.isfinite(a.reward_scaling) or a.reward_scaling<=0:
        p.error('invalid PPO scalar setting')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2))
    compile_s=0.
    def compilation(event, duration, **kwargs):
        nonlocal compile_s
        if event == '/jax/core/compile/backend_compile_duration':
            compile_s += duration
            if duration > 5: print(f'COMPILE +{duration:.1f}s total={compile_s:.1f}s wall={time.monotonic()-start:.1f}s',flush=True)
    start=time.monotonic(); limit=a.seconds
    from wall_guard import BaselineGuard
    baseline_guard = BaselineGuard(a.baseline_check_after,a.baseline_margin) if a.baseline_check_after is not None else None
    guards = [('BASELINE',baseline_guard)] if baseline_guard else []
    if a.growth_check_after is not None: guards.append(('GROWTH',BaselineGuard(a.growth_check_after,-a.growth_min_gain)))
    run_start = a.run_start_monotonic if a.run_start_monotonic is not None else start
    jax.monitoring.register_event_duration_secs_listener(compilation)
    options=env_options(a)
    env=HeianEnv(a.reference,a.scene,**options); eval_env=HeianEnv(a.reference,a.scene,rsi=False,**options)
    print('COLLECTION '+json.dumps(dict(steps=a.batch_size*a.num_minibatches*a.unroll_length,
          learning_rate_schedule=a.learning_rate_schedule)),flush=True)
    # Short PPO epochs expose warm throughput even in a small CPU dry run.
    # Speed measures the actual PPO updates, excluding checkpoint/evaluation I/O.
    evals=max(a.evals, math.ceil(a.steps/(a.envs*a.speed_chunk))+1) if a.mode=='speed' else a.evals
    speed_epochs=0; first_compile=None
    best=[]; latest=None; score=-float('inf'); gate_checked=False; speed_checked=False; growth_checked=False
    def progress(n,m):
        nonlocal score,best,gate_checked,speed_epochs,first_compile,speed_checked,growth_checked
        row={'steps':int(n),'wall_s':time.monotonic()-start,'reference_steps':env.n-1,'eval_from_phase_zero':True,**{k:float(v) for k,v in m.items()}}
        score=row.get('eval/episode_reward',score)
        with (out/'curve.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k in ('steps','wall_s','eval/episode_reward','eval/avg_episode_length','training/sps')}),flush=True)
        for guard_name,guard in guards:
            verdict = guard.observe(int(n), row.get('eval/avg_episode_length',float('nan')), time.monotonic()-run_start)
            if verdict:
                message = f'{guard_name}_{verdict} steps={n} length={row["eval/avg_episode_length"]} baseline={guard.baseline} margin={guard.margin}'
                print(message,flush=True)
                (out/f'{guard_name.lower()}_check.json').write_text(json.dumps(dict(verdict=verdict,steps=int(n),length=row['eval/avg_episode_length'],baseline=guard.baseline,run_wall_s=time.monotonic()-run_start),indent=2)+'\n')
                # Brax invokes policy_params_fn before this evaluation callback.
                if verdict == 'STOP':raise TimeoutError(message)
        if a.mode=='speed' and int(n)>0:
            speed_epochs += 1
            if first_compile is None: first_compile=compile_s
            sps=row.get('training/sps',float('nan'))
            valid=speed_epochs>1 and math.isfinite(sps) and sps>0
            verdict=('STOP' if sps<3000 else 'REDUCE' if sps<200000000/21600 else 'GO') if valid else 'WARMUP'
            if jax.default_backend() != 'gpu' and valid: verdict='CPU_ONLY'
            summary={'first_compile_s':first_compile,'steady_step_s':sps if valid else None,
                     'envs':a.envs,'gpu_name':jax.devices()[0].device_kind,
                     'backend':jax.default_backend(),'decision':verdict,
                     'stop_below_step_s':3000,'target_step_s':200000000/21600,
                     'first_epoch_wall_s':row['wall_s'] if speed_epochs==1 else None}
            with (out/'speed.jsonl').open('a') as f:f.write(json.dumps(summary)+'\n')
            print('SPEED '+json.dumps(summary),flush=True)
        if latest is not None:
            best=sorted(best+[(score,str(latest))],reverse=True)[:2]
            keep={str(latest),*(x[1] for x in best)}
            for old in out.glob('policy_*.npz'):
                if str(old) not in keep:old.unlink()
        if a.move1_guards and int(n)>0:
            if not speed_checked:
                speed_checked=True
                sps=row.get('training/sps',float('nan'))
                verdict='SPEED_GO' if math.isfinite(sps) and sps>=a.speed_stop_sps else 'SPEED_STOP'
                print(f'{verdict} steps={n} sps={sps} threshold={a.speed_stop_sps}',flush=True)
                if verdict=='SPEED_STOP':raise TimeoutError('Move1 speed stop')
            if not growth_checked and int(n)>=a.growth_check_steps:
                growth_checked=True
                length=row.get('eval/avg_episode_length',float('nan'))
                verdict='GROWTH_GO' if math.isfinite(length) and length>a.growth_min_length else 'GROWTH_STOP'
                print(f'{verdict} steps={n} length={length} threshold={a.growth_min_length}',flush=True)
                if verdict=='GROWTH_STOP':raise TimeoutError('Move1 growth stop')
        gate=decision(row) if not gate_checked and not a.disable_stop_line else None
        if gate:
            gate_checked=True
            print(gate,flush=True)
            with (out/'stop_line.log').open('a') as f:f.write(gate+'\n')
            if 'decision=STOP ' in gate:raise TimeoutError('50M stop line: repair reference')
        if int(n)>0 and time.monotonic()-start>=limit:
            raise TimeoutError('Time budget reached after checkpoint and evaluation')
    def save(n,make_policy,params):
        nonlocal latest,best
        if int(n)==0:return
        path=out/f'policy_{int(n)}.npz'; temp=path.with_suffix('.tmp')
        weights_io.save(temp,jax.device_get(params))
        temp.replace(path);latest=path
        mark=out/'latest.tmp'; mark.write_text(str(path.resolve())); mark.replace(out/'latest.txt')

    restored=None
    if a.restore:
        restored=weights_io.load(a.restore)
    schedule_options = {}
    if a.learning_rate_schedule == 'adaptive_kl':
        from brax.training.agents.ppo import optimizer as ppo_optimizer
        schedule_options = dict(learning_rate_schedule=ppo_optimizer.LRSchedule.ADAPTIVE_KL, desired_kl=.01)
    try:
        ppo.train(environment=env,eval_env=eval_env,num_timesteps=a.steps,num_envs=a.envs,episode_length=env.n-1,action_repeat=1,unroll_length=a.unroll_length,batch_size=a.batch_size,num_minibatches=a.num_minibatches,num_updates_per_batch=a.num_updates_per_batch,learning_rate=a.learning_rate,entropy_cost=a.entropy_cost,discounting=a.discounting,reward_scaling=a.reward_scaling,num_evals=evals,num_eval_envs=(a.eval_envs or a.envs),network_factory=functools.partial(factory,policy_hidden_layer_sizes=a.policy_hidden_layer_sizes,value_hidden_layer_sizes=a.value_hidden_layer_sizes),normalize_observations=True,seed=a.seed,progress_fn=progress,policy_params_fn=save,wrap_env_fn=wrap,restore_params=restored,run_evals=a.mode!='speed',**schedule_options)
    except TimeoutError as e: print(str(e),flush=True)
    finally:
        jax.monitoring.unregister_event_duration_listener(compilation)
if __name__=='__main__':main()
