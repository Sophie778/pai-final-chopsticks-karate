"""Phase-conditioned G1 tracking. Rewards and their weights are kept here."""
import step2_runtime
from pathlib import Path
import numpy as np
import mujoco
from mujoco import mjx
import jax
import jax.numpy as jp
from brax.envs.base import Env, State
from self_collision import CapsuleProxies
from step4_recipe import apply_pd

WEIGHTS = dict(joint=2., position=2., orientation=1., velocity=.5,
               contact=.5, slip=-.2, smooth=-.01, torque=-.00001, kime=.3,
               self_collision=-1.)

# Link-origin heights in metres; head mesh is rigidly attached to torso_link.
# These are conservative fall proxies, not mesh/ground collision distances.
FALL_HEIGHTS = {'left_knee_link': .08, 'right_knee_link': .08,
                'pelvis': .25, 'left_wrist_yaw_link': .06,
                'right_wrist_yaw_link': .06, 'torso_link': .30}

class HeianEnv(Env):
    def __init__(self, reference=None, scene=None, randomize=True, rsi=True, recipe="legacy", pd_mode=None,
                 rsi_velocity=None, start_sampling="uniform", kime_hand=None,
                 kime_torso_weight=None, kime_weight=.3, kime_window="legacy", collision_proxy="legacy", stiff_hz=20., body_tracking=False, kime_speed_scale=20., com_tracking=False, hand_position_weight=0., start_bank=None, posture_weight=0.):
        root = step2_runtime.ROOT
        self.m = mujoco.MjModel.from_xml_path(str(scene or root/'data/unitree_g1/scene.xml'))
        self.weights = {**WEIGHTS, "kime": kime_weight}
        self.body_tracking = body_tracking
        self.com_tracking = com_tracking
        if com_tracking:
            self.weights.update(com_position=1., com_velocity=1.)
        if not np.isfinite(kime_speed_scale) or kime_speed_scale <= 0:
            raise ValueError('kime_speed_scale must be finite and positive')
        self.kime_speed_scale = kime_speed_scale  # legacy kime window only
        if body_tracking:
            self.weights.update(body_orientation=1., body_angular_velocity=1.)
        if not np.isfinite(kime_weight) or kime_weight < 0:
            raise ValueError("kime_weight must be finite and nonnegative")
        if hand_position_weight: self.weights['hand_position'] = hand_position_weight
        self.hand_position_weight = hand_position_weight
        self.posture_weight = posture_weight
        if posture_weight: self.weights.update(head_height=posture_weight, torso_upright=posture_weight)
        self.kime_window = kime_window
        self.recipe = recipe
        self.start_sampling = start_sampling
        self.rsi_velocity = recipe == 'bm' if rsi_velocity is None else rsi_velocity
        self.action_scale = jp.array(apply_pd(self.m, pd_mode or recipe, stiff_hz))
        self.kime_torso_weight = (.1 if recipe == 'bm' else 0.) if kime_torso_weight is None else kime_torso_weight
        if not np.isfinite(self.kime_torso_weight) or self.kime_torso_weight < 0:
            raise ValueError('kime_torso_weight must be nonnegative and finite')
        if kime_hand is None:
            kime_hand = 'auto' if recipe == 'bm' else 'right'
        if kime_hand == 'auto':
            name = Path(reference or '').stem
            if 'move1c' in name or 'move1d' in name or 'move1e' in name or 'move1f' in name: kime_hand = 'left'
            elif 'move2h' in name: kime_hand = 'right'
            elif 'move12' in name: kime_hand = 'both'   # left gedan-barai, then right oi-zuki
            else: raise ValueError('Specify --kime-hand for this reference')
        self.kime_hand = kime_hand
        self.kime_index = 1 if kime_hand == 'right' else 0
        # Keep XML/visual geometry intact. Only 8 sole spheres collide with floor;
        # Asymmetric masks exclude both self collisions and left/right foot collisions.
        self.floor = self.m.geom('floor').id
        foot_bodies = [self.m.body(x).id for x in
                       ('left_ankle_roll_link', 'right_ankle_roll_link')]
        sole = np.isin(self.m.geom_bodyid, foot_bodies) & (self.m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        self.m.geom_contype[:] = 0
        self.m.geom_conaffinity[:] = 0
        self.m.geom_contype[self.floor] = 1
        self.m.geom_conaffinity[sole] = 1
        assert sole.sum() == 8 and self.m.npair == 0
        self.proxies = CapsuleProxies(self.m, mode=collision_proxy)
        self.fall_ids = np.array([self.m.body(x).id for x in FALL_HEIGHTS])
        self.fall_heights = jp.array(list(FALL_HEIGHTS.values()))
        # There is no separate head body. Track the head mesh centre in world space.
        self.head_geom = next(g for g in range(self.m.ngeom)
                              if self.m.geom_dataid[g] == self.m.mesh('head_link').id)
        self.head_height = .35
        print('MJX model conversion started', flush=True)
        self.model = mjx.put_model(self.m)
        print('MJX model conversion finished', flush=True)
        self.randomize, self.rsi = randomize, rsi
        # Practise the second move only: states recorded at the seam under the first-move policy.
        self.bank = None
        if start_bank:
            b = np.load(start_bank)
            self.bank = {k: jp.array(b[k], dtype=jp.float32) for k in ('qpos', 'qvel', 'previous')}
        self.nsub = round(.02 / self.m.opt.timestep)
        assert np.isclose(self.nsub*self.m.opt.timestep, .02)
        ref = np.load(reference or root/'reference/move12.npz')
        q = ref['qpos']; self.q = jp.array(q); self.contacts = jp.array(ref['contact'])
        self.n = len(q)
        # Optional servo target offset (rad), e.g. feed-forward knee support during the step.
        self.target_offset = jp.array(ref['target_offset'], dtype=jp.float32) if 'target_offset' in ref else None
        self.seam = int(ref['seam']) if kime_hand == 'both' else self.n   # first frame of the second move
        # Phase angle seen by the policy. The first move keeps the clock of its own reference.
        self.phase_angle = jp.array(ref['phase_angle'], dtype=jp.float32) if 'phase_angle' in ref else None
        self.ids = np.array([self.m.body(x).id for x in ('left_wrist_yaw_link', 'right_wrist_yaw_link', 'left_ankle_roll_link', 'right_ankle_roll_link', 'torso_link')])
        positions=[]; all_positions=[]; velocities=[]
        d=mujoco.MjData(self.m)
        if body_tracking:
            orientations=[]; angular_velocities=[]
        coms=[]; ups=[]
        for i, pose in enumerate(q):
            d.qpos[:]=pose; mujoco.mj_forward(self.m,d)
            coms.append(d.subtree_com[1].copy())
            positions.append(d.xpos[self.ids].copy()); all_positions.append(d.xpos[1:].copy())
            ups.append(d.xmat[self.ids[4]].reshape(3,3)[:,2].copy())
            v=np.zeros(self.m.nv)
            mujoco.mj_differentiatePos(self.m,v,.02,q[max(i-1,0)],q[min(i+1,len(q)-1)])
            velocities.append(v/(2 if 0<i<len(q)-1 else 1))
            if body_tracking:
                d.qvel[:]=velocities[-1]
                mujoco.mj_forward(self.m,d)
                orientations.append(d.xquat[self.ids].copy())
                # cvel is COM-centred, world-oriented; its first 3 values are angular.
                angular_velocities.append(d.cvel[self.ids,:3].copy())
        self.pos=jp.array(np.array(positions)); self.all_pos=jp.array(np.array(all_positions)); self.vel=jp.array(np.array(velocities))
        self.com=jp.array(np.array(coms))
        self.up_ref=jp.array(np.array(ups)); self.head_ref=self.pos[:,4,2]+.4*self.up_ref[:,2]
        if body_tracking:
            self.body_quat=jp.array(np.array(orientations))
            self.body_angvel=jp.array(np.array(angular_velocities))
        speed=np.linalg.norm(np.gradient(np.array(positions)[:,self.kime_index],.02,axis=0),axis=1)
        self.kime=jp.array((speed<.1) | (np.arange(self.n)>=self.n-15))
        self.kime_hands = jp.full(self.n, self.kime_index)
        if kime_hand == 'both':
            if kime_window != 'legacy': raise ValueError('both hands support the legacy kime window only')
            right = np.linalg.norm(np.gradient(np.array(positions)[:, 1], .02, axis=0), axis=1)
            frames = np.arange(self.n)
            self.kime = jp.array(np.where(frames < self.seam, speed < .1, right < .1) | (frames >= self.n-15))
            self.kime_hands = jp.array((frames >= self.seam).astype(int))
        if kime_window == 'v2':
            from kime_metric import reference_stop
            self.t_stop_frame = reference_stop(np.array(positions)[:, self.kime_index])
            frames = np.arange(self.n)
            self.kime = jp.array((frames >= self.t_stop_frame) & (frames <= self.t_stop_frame+30))
        self.motion = jp.array(np.max(np.abs(velocities), axis=1) > .1)
        self.num_bins = max(1, int(np.ceil((self.n-1)*.02)))
        self.floor=self.m.geom('floor').id
        self.foot_geom=jp.array(sole)
        self.foot_side=jp.array(np.stack([self.m.geom_bodyid==b for b in self.ids[2:4]]))

    @property
    def action_size(self): return 29
    @property
    def observation_size(self): return 2+29+29+3+3+3*36+29
    @property
    def backend(self): return 'mjx'
    @property
    def dt(self): return .02

    def low_links(self,d):
        return (jp.any(d.xpos[self.fall_ids,2] < self.fall_heights)
                | (d.geom_xpos[self.head_geom,2] < self.head_height))

    def native_fallen(self,d):
        return bool(d.qpos[2] < .45 or d.xmat[1].reshape(3,3)[2,2] < .5
                    or np.any(d.xpos[self.fall_ids,2] < np.array(self.fall_heights))
                    or d.geom_xpos[self.head_geom,2] < self.head_height
                    or not np.isfinite(d.qpos).all())

    def _obs(self,d,i,a):
        phase=2*jp.pi*i/(self.n-1) if self.phase_angle is None else self.phase_angle[i]
        future=self.q[jp.minimum(i+jp.array([1,5,10]),self.n-1)]
        # Subtract the live base position; make future quaternions relative to its orientation.
        from mujoco.mjx._src.math import quat_mul, quat_inv
        quat=jax.vmap(lambda q: quat_mul(quat_inv(d.qpos[3:7]),q))(future[:,3:7])
        future=jp.concatenate([future[:,:3]-d.qpos[:3],quat,future[:,7:]],axis=1)
        return jp.concatenate([jp.array([jp.sin(phase),jp.cos(phase)]),d.qpos[7:],d.qvel[6:],d.xmat[1].T@jp.array([0.,0.,-1.]),d.qvel[3:6],future.ravel(),a])

    def sample_phase(self, key, failure_ema=None):
        if not self.rsi:
            return jp.array(0)
        if self.start_sampling == 'adaptive' and failure_ema is not None:
            kb, kt = jax.random.split(key)
            weights = failure_ema + .1/self.num_bins
            b = jax.random.categorical(kb, jp.log(weights))
            lo = b*50
            hi = jp.minimum(lo+50, self.n-1)
            return jax.random.randint(kt, (), lo, hi)
        return jax.random.randint(key, (), 0, self.n-1)

    def reset(self,rng, failure_ema=None):
        k1,k2,k3,k4=jax.random.split(rng,4)
        i=self.sample_phase(k1, failure_ema)
        noise=jax.random.uniform(k2,(29,),minval=-.015,maxval=.015)*self.randomize
        previous=jp.zeros(29); start_q=self.q[i]; start_v=self.vel[i] if self.rsi_velocity else jp.zeros(self.m.nv)
        if self.bank is not None:
            # Half the episodes (all of them in evaluation) start where the first policy hands over.
            ka,kb,kc=jax.random.split(jax.random.fold_in(rng,7),3)
            handover=jax.random.bernoulli(ka,.5) | (not self.rsi)
            row=jax.random.randint(kb,(),0,self.bank['qpos'].shape[0])
            i=jp.where(handover,self.seam,jax.random.randint(kc,(),self.seam,self.n-1))
            start_q=jp.where(handover,self.bank['qpos'][row],self.q[i]); start_v=jp.where(handover,self.bank['qvel'][row],self.vel[i])
            previous=jp.where(handover,self.bank['previous'][row],previous); noise=jp.where(handover,0.,noise)
        q=start_q.at[7:].add(noise)
        mass=1.+self.randomize*jax.random.uniform(k3,(),minval=-.05,maxval=.05)
        friction=1.+self.randomize*jax.random.uniform(k4,(),minval=-.1,maxval=.1)
        model=self.model.replace(body_mass=self.model.body_mass*mass,body_inertia=self.model.body_inertia*mass,geom_friction=self.model.geom_friction.at[:,0].multiply(friction))
        d=mjx.make_data(self.m).replace(qpos=q,qvel=start_v,ctrl=q[7:])
        d=mjx.forward(model,d)
        info=dict(phase=i,previous=previous,mass=mass,friction=friction,fallen=jp.array(False))
        metrics={k:jp.array(0.) for k in self.weights}; metrics['position_mm']=jp.array(0.)
        if self.recipe == 'bm' or self.start_sampling == 'adaptive':
            info.update(start_phase=i, start_motion=self.motion[i])
        return State(d,self._obs(d,i,info['previous']),jp.array(0.),jp.array(0.),metrics,info)

    def body_tracking_terms(self, d, frame):
        """BeyondMimic exponential forms/stds, applied in world space like position.

        Official source (revision 9db915838b17785c6fec90c91fe80b95b147e1bd):
        https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/rewards.py#L37-L66
        Same tree: tracking_env_cfg.py#L199-L213 (std .4 / 3.14, weights 1).
        Unlike BM's heading-aligned orientation, use world targets to match our
        existing world-position tracking and penalize torso heading drift too.
        """
        from mujoco.mjx._src.math import quat_mul, quat_inv
        delta = jax.vmap(quat_mul)(d.xquat[self.ids],
                                   jax.vmap(quat_inv)(self.body_quat[frame]))
        # Shortest rotation angle; abs(w) makes q and -q equivalent.
        angle = 2*jp.arctan2(jp.linalg.norm(delta[:,1:], axis=-1), jp.abs(delta[:,0]))
        angular_error = jp.sum((d.cvel[self.ids,:3]-self.body_angvel[frame])**2, axis=-1)
        return dict(body_orientation=jp.exp(-jp.mean(angle**2)/.4**2),
                    body_angular_velocity=jp.exp(-jp.mean(angular_error)/3.14**2))

    def step(self,state,action):
        i=state.info['phase']; a=jp.clip(action,-1,1)
        model=self.model.replace(body_mass=self.model.body_mass*state.info['mass'],body_inertia=self.model.body_inertia*state.info['mass'],geom_friction=self.model.geom_friction.at[:,0].multiply(state.info['friction']))
        # Interpolate the reference at every physical substep, as in the native replay.
        def sub(d,k):
            alpha=k/self.nsub
            target=(1-alpha)*self.q[i,7:]+alpha*self.q[jp.minimum(i+1,self.n-1),7:]+self.action_scale*a
            if self.target_offset is not None: target=target+(1-alpha)*self.target_offset[i]+alpha*self.target_offset[jp.minimum(i+1,self.n-1)]
            return mjx.step(model,d.replace(ctrl=jp.clip(target,self.m.jnt_range[1:,0],self.m.jnt_range[1:,1]))),None
        d,_=jax.lax.scan(sub,state.pipeline_state,jp.arange(self.nsub))
        d=mjx.forward(model,d); j=jp.minimum(i+1,self.n-1)
        c=d.contact; g1=jp.maximum(c.geom1,0); g2=jp.maximum(c.geom2,0)
        touching=(c.dist<0)&((g1==self.floor)|(g2==self.floor))
        other=jp.where(g1==self.floor,g2,g1)
        feet=jp.any(self.foot_side[:,other]&touching[None,:],axis=1)
        bad=self.low_links(d)
        bodyvel=(d.xpos[self.ids]-state.pipeline_state.xpos[self.ids])/.02
        # Exponential similarities stay in [0,1]; penalties below discourage waste.
        terms=dict(
          self_collision=self.proxies.penalty(d),
          joint=jp.exp(-4*jp.mean((d.qpos[7:]-self.q[j,7:])**2)),
          position=jp.exp(-40*jp.mean((d.xpos[self.ids]-self.pos[j])**2)),
          orientation=jp.exp(-10*(1-jp.dot(d.qpos[3:7],self.q[j,3:7])**2)),
          velocity=jp.exp(-.1*jp.mean((d.qvel-self.vel[j])**2)),
          contact=jp.mean(feet==self.contacts[j]),
          slip=jp.sum(jp.sum(bodyvel[2:4,:2]**2,axis=1)*feet),
          smooth=jp.mean((a-state.info['previous'])**2),
          torque=jp.mean(d.actuator_force**2),
          kime=jp.where(self.kime[j],jp.exp(-self.kime_speed_scale*(jp.sum(bodyvel[self.kime_hands[j]]**2)+self.kime_torso_weight*jp.sum(bodyvel[4]**2))),0.))
        if self.hand_position_weight:
            # Both fists at the right place while a technique is held (std 5 cm).
            hand_error2=jp.sum((d.xpos[self.ids[:2]]-self.pos[j,:2])**2,axis=1)
            terms['hand_position']=jp.where(self.kime[j],jp.mean(jp.exp(-hand_error2/.05**2)),0.)
        if self.posture_weight:
            # Written rule of the form: the head keeps its height, the trunk does not lean.
            up=d.xmat[self.ids[4]].reshape(3,3)[:,2]
            head=d.xpos[self.ids[4],2]+.4*up[2]
            terms['head_height']=jp.exp(-(head-self.head_ref[j])**2/.03**2)
            terms['torso_upright']=jp.exp(-jp.arccos(jp.clip(up@self.up_ref[j],-1.,1.-1e-6))**2/.14**2)
        if self.com_tracking:
            # Whole-body centre of mass, world frame: position (std 10 cm) and
            # per-step velocity (std 20 cm/s) against the reference.
            com=d.subtree_com[1]
            com_error=com-self.com[j]
            com_vel_error=((com-state.pipeline_state.subtree_com[1])-(self.com[j]-self.com[i]))/.02
            terms['com_position']=jp.exp(-jp.sum(com_error**2)/.1**2)
            terms['com_velocity']=jp.exp(-jp.sum(com_vel_error**2)/.2**2)
        if self.body_tracking:
            terms.update(self.body_tracking_terms(d,j))
        if self.kime_window == 'v2':
            # BM/PBHC-style exponential velocity and position similarities.
            speed2 = jp.sum(bodyvel[self.kime_index]**2)
            error2 = jp.sum((d.xpos[self.ids[self.kime_index]]-self.pos[j,self.kime_index])**2)
            terms['kime'] = jp.where(self.kime[j], (.5*jp.exp(-4*speed2)+.5*jp.exp(-100*error2)), 0.)
        fallen=(d.qpos[2]<.45)|(d.xmat[1,2,2]<.5)|bad|~jp.all(jp.isfinite(d.qpos))
        done=fallen|(j>=self.n-1)
        metrics={**state.metrics,**terms,'position_mm':1000*jp.mean(jp.linalg.norm(d.xpos[1:]-self.all_pos[j],axis=1))}
        info={**state.info,'phase':j,'previous':a,'fallen':fallen}
        return state.replace(pipeline_state=d,obs=self._obs(d,j,a),reward=sum(self.weights[k]*v for k,v in terms.items()),done=done.astype(jp.float32),metrics=metrics,info=info)
