"""join_moves.py MOVE2.npz OUT.npz : gedan-barai (0.8 s hold) followed by an oi-zuki; adds the seam and the policy clock."""
import sys, numpy as np
A = np.load('work/gedan_50hz.npz'); B = np.load(sys.argv[1]); s = 124
Q = np.r_[A['qpos'][:s], B['qpos']]; n = len(Q); i = np.arange(n); end = 2*np.pi*(s-1)/173
ph = np.where(i < s, 2*np.pi*i/173, end+(i-(s-1))/(n-1-(s-1))*(2*np.pi*.99-end))   # first move keeps its own clock
np.savez_compressed(sys.argv[2], qpos=Q, t=i*.02, contact=np.r_[A['contact'][:s], B['contact']], source_frames=i.astype(float), seam=s, phase_angle=ph.astype('f4'))
print(sys.argv[2], n)
