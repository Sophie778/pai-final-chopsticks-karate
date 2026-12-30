"""Causal 50 Hz teacher. No noise generator, reference recording or renderer."""
import numpy as np

from teacher import ChopsticksEnv as V3, smooth, forces


class ChopsticksEnv(V3):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.delay = 0.
        self.retry = None
        self.events = []
        self.anchor = self.initial_xy.copy()
        self.correction = np.zeros(3)
        self.reset_prediction()
        return result

    def reset_prediction(self):
        self.sent = None
        self.errors = np.zeros((3, 23))
        self.last = np.zeros(23)
        self.slope = np.zeros(23)

    def disturbance(self):
        # Only last step's applied targets are known. Translation is an
        # increment, whereas hand_goal already contains absolute angles.
        if self.sent is None:
            return np.zeros(23)
        residual = np.r_[self.goal, self.hand_goal] - self.sent
        delta = residual.copy()
        delta[3:] -= self.last[3:]
        self.last = residual
        self.errors[:-1] = self.errors[1:]
        self.errors[-1] = delta
        a, b, c = self.errors
        j = self.steps % 5
        if j == 0:
            # Backward derivative at the end of the previous cubic.
            self.slope = (11*c - 7*b + 2*a)/6
            estimate = .8*self.slope
        elif j == 1:
            # Approximate the new curvature, assuming a small end slope.
            estimate = 2.36*c - 1.5*self.slope
        elif j == 2:
            # x(t) = x0 + v t + A t^2 + B t^3. Recover A and B
            # from two increments and the incoming slope.
            B = (c-3*b+2*self.slope)/4
            estimate = 5*b-4*self.slope+14*B
        else:
            estimate = 3*c-3*b+a
        # A stuck actuator can keep reporting an unchanged target.
        # Bound the prediction so the attempted correction cannot wind up.
        return np.r_[np.clip(estimate[:3], -.006, .006),
                     np.clip(residual[3:]+estimate[3:], -.12, .12)]

    def motion(self, t):
        # Reduce unsupported carry time. Keep v3's turn and withdrawal.
        if 3. < t < 6.5:
            t = min(6.5, 3.+(t-3.)*1.3)
        return self.targets(t)

    def approach(self, t, goal):
        """Reconstruct palm target using the bean and both measured tips."""
        d = self.data
        bean = d.xpos[self.ids[self.target]]
        tip = (d.site('tipA').xpos + d.site('tipB').xpos)*.5
        prev, _, _ = self.targets(t-self.dt)
        yaw = np.deg2rad(self.yaw)
        c, s = np.cos(yaw), np.sin(yaw)
        # Approximate displacement of the tip midpoint from tip A
        # as a function of the last commanded opening.
        g = self.opening + (self.squeeze-self.opening)*smooth(t-self.dt, 2.2, 2.9)
        u = np.clip(g/self.opening, 0., 1.)
        rel = np.array([self.x+3*max(g-.04, 0), self.y-1.08*max(g-.04, 0), self.z])
        rel += np.array([-6.3-5.4*u, 1.8*u+.3, -.18*u+.1*(1-u)])
        r = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        expected = np.r_[self.anchor, .5] + r@rel*.001
        expected[2] += .035*(1-smooth(t-self.dt, 1.4, 2.1))
        # Remove the known commanded palm translation from the observed
        # bias, so correcting it does not double the position servo gain.
        bias = tip - expected - (self.goal-prev-np.r_[self.anchor-self.initial_xy, 0.])
        bias = np.sign(bias)*np.maximum(abs(bias)-[.0008,.0008,.00023], 0.)
        correction = np.r_[bean[:2]-self.anchor, bean[2]-.50325] - .6*bias
        self.correction += .25*(np.clip(correction, -.004, .004)-self.correction)
        return goal + self.correction

    def teacher(self, obs=None):
        t = (self.steps+1)*self.dt - self.delay
        if self.aborted:
            return np.r_[np.zeros(6), self.hand_goal].astype(np.float32)
        err = self.disturbance()
        if 3.00001 < t <= 4.05 and min(forces(self)) <= 1e-4:
            bean = self.data.xpos[self.ids[self.target]]
            if not self.events and np.linalg.norm(bean[:2]-[.038, 0]) > .015:
                self.events.append(self.steps)
                self.retry = (self.goal.copy(), self.hand_goal.copy())
                # Once a grasp has failed the previous error history
                # may reflect a stalled actuator. Restart from rest.
                self.reset_prediction()
                err = np.zeros(23)
                self.delay = (self.steps+45)*self.dt-1.4
                t = (self.steps+1)*self.dt-self.delay
            elif abs(t-3.02) < .001:
                self.aborted = True
                return np.r_[np.zeros(6), self.hand_goal].astype(np.float32)
        if self.retry is not None and t <= 1.40001:
            start, hand0 = self.retry
            self.anchor = self.data.xpos[self.ids[self.target],:2].copy()
            hover, rot, hand = self.targets(1.4)
            hover[:2] += self.anchor-self.initial_xy
            goal = start+(hover-start)*smooth(t,.8,1.4)
            goal[2] = start[2]+(hover[2]-start[2])*smooth(t,.6,1.05)
            hand = hand0+(hand-hand0)*smooth(t,.5,.95)
            rot = 0.
            self.correction[:] = 0.
        else:
            goal, rot, hand = self.motion(t)
            goal[:2] += (self.anchor-self.initial_xy)*(1-smooth(t,3.23,4.08))
            if 1.40001 < t <= 3.00001:
                goal = self.approach(t, goal)
            elif t > 3.:
                goal += self.correction*(1-smooth(t,3.23,4.08))
        # Spread the correction of any unexpected palm error over several
        # samples, avoiding a sudden reversal while holding the bean.
        wanted = goal.copy()
        if self.sent is not None:
            goal += .66*(self.goal-self.wanted)
        self.wanted = wanted
        action = np.r_[goal-self.goal-err[:3], 0., 0., rot, hand-err[3:]].astype(np.float32)
        self.sent = np.r_[self.goal+action[:3], action[6:]]
        return action
