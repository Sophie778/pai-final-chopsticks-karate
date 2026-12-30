"""Opt-in BeyondMimic settings; survey_recipes_20261222 rows 3, 4, 6."""
import argparse
import numpy as np

PPO_BM = dict(envs=4096, unroll_length=24, num_minibatches=4,
              num_updates_per_batch=5, learning_rate=1e-3, entropy_cost=.005,
              discounting=.99, policy_hidden_layer_sizes=(512,256,128),
              value_hidden_layer_sizes=(512,256,128), learning_rate_schedule='adaptive_kl')


def apply_pd(model, mode, stiff_hz=20.):
    """Keep source XML intact; MuJoCo position servo uses gain and affine bias."""
    if mode == 'legacy':
        return np.full(model.nu, .25)
    if not np.isfinite(stiff_hz) or stiff_hz <= 0:
        raise ValueError('stiff_hz must be finite and positive')
    for a in range(model.nu):
        joint = model.joint(int(model.actuator_trnid[a, 0]))
        name = joint.name
        if 'hip_roll' in name or 'knee' in name:
            inertia = .025101925
        elif 'hip_' in name or name == 'waist_yaw_joint':
            inertia = .010177520
        elif 'ankle_' in name or name in ('waist_roll_joint', 'waist_pitch_joint'):
            inertia = 2*.003609725
        elif 'wrist_pitch' in name or 'wrist_yaw' in name:
            inertia = .00425
        else:
            inertia = .003609725
        model.dof_armature[joint.dofadr] = inertia
        upper = name.startswith(('waist_', 'left_shoulder_', 'right_shoulder_', 'left_elbow_', 'right_elbow_', 'left_wrist_', 'right_wrist_'))
        omega = 2*np.pi*(stiff_hz if mode == 'bm_stiff' and upper else 10)
        kp, kd = inertia*omega**2, 4*inertia*omega
        model.actuator_gainprm[a, 0] = kp
        model.actuator_biasprm[a, 1:3] = (-kp, -kd)
    limits = np.min(np.abs(model.actuator_forcerange), axis=1)
    return .25*limits/model.actuator_gainprm[:, 0]


def add_env_arguments(parser):
    parser.add_argument('--kime-speed-scale', type=float, default=20.,
                        help='legacy kime reward exp(-scale*speed^2); smaller keeps a gradient at 0.5 m/s')
    parser.add_argument('--posture-weight', type=float, default=0., help='head height and upright trunk against the reference')
    parser.add_argument('--start-bank', help='npz of states at the seam; training then covers the second move only')
    parser.add_argument('--hand-position-weight', type=float, default=0., help='both fists at the reference position while a technique is held')
    parser.add_argument('--com-tracking', action=argparse.BooleanOptionalAction, default=False,
                        help='track whole-body centre-of-mass position and velocity')
    parser.add_argument('--body-tracking', action=argparse.BooleanOptionalAction, default=False,
                        help='track world orientation and angular velocity of position reward bodies')
    parser.add_argument('--recipe', choices=['legacy','bm'], default='legacy',
                        help='bm: joint PD, reference reset velocity, fresh starts, hand/torso kime and PPO defaults')
    parser.add_argument('--pd-mode', choices=['legacy','bm','bm_stiff'])
    parser.add_argument('--stiff-hz', type=float, default=20.)
    parser.add_argument('--rsi-velocity', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--start-sampling', choices=['uniform','adaptive'], default='uniform')
    parser.add_argument('--kime-hand', choices=['auto','left','right','both'])
    parser.add_argument('--kime-torso-weight', type=float)
    parser.add_argument('--kime-weight', type=float, default=.3)
    parser.add_argument('--kime-window', choices=['legacy','v2'], default='legacy')
    parser.add_argument('--collision-proxy', choices=['legacy','v2','v3'], default='legacy')


def env_options(args):
    return dict(posture_weight=args.posture_weight, start_bank=args.start_bank, hand_position_weight=args.hand_position_weight, com_tracking=args.com_tracking, body_tracking=args.body_tracking, kime_speed_scale=args.kime_speed_scale, recipe=args.recipe, pd_mode=args.pd_mode, stiff_hz=args.stiff_hz, rsi_velocity=args.rsi_velocity,
                start_sampling=args.start_sampling, kime_hand=args.kime_hand,
                kime_torso_weight=args.kime_torso_weight, kime_weight=args.kime_weight,
                kime_window=args.kime_window, collision_proxy=args.collision_proxy)
