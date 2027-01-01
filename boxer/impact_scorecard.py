"""Independent fist-only impact events, not proximity or sustained force reward."""
from __future__ import annotations

import numpy as np


class ImpactScorecard:
    """One event per hand contact, requiring active pre-impact fist motion.

    A separated hand rearms after 100 ms; a 200 ms cooldown limits chatter.
    Contact impulses are integrated over the first 80 ms, never accumulated
    indefinitely by leaning. Thresholds are fixed before the boxing pilot.
    """

    minimum_impulse = .5  # N s
    minimum_closing_speed = .3  # m/s, relative to the legal target
    minimum_fist_speed = .2  # m/s toward target relative to own torso
    contact_window = .08
    release_seconds = .10
    cooldown_seconds = .20

    def __init__(self):
        self.reset()

    def reset(self):
        self.engaged = np.zeros((2, 2), bool)
        self.eligible = np.zeros((2, 2), bool)
        self.scored = np.zeros((2, 2), bool)
        self.impulse = np.zeros((2, 2))
        self.age = np.zeros((2, 2))
        self.absent = np.full((2, 2), self.release_seconds)
        self.last_score = np.full((2, 2), -np.inf)
        # Speeds at contact onset, kept for the punch-power record (``log``).
        self.onset_closing = np.zeros((2, 2))
        self.onset_advancing = np.zeros((2, 2))
        self.log = []
        self.open_entry = {}            # (corner, hand) -> log entry still gathering impulse

    def idle(self, dt):
        """``update`` for a substep in which no hand touches a target."""
        self.absent += dt
        self.engaged &= self.absent < self.release_seconds

    def update(self, present, impulses, closing, advancing, time, dt, both_up=True):
        present = np.asarray(present, bool)
        impulses, closing, advancing = map(np.asarray, (impulses, closing, advancing))
        if any(a.shape != (2, 2) for a in (present, impulses, closing, advancing)):
            raise ValueError('scorecard inputs must have shape (2, 2)')
        if not all(np.isfinite(a).all() for a in (impulses, closing, advancing)):
            raise FloatingPointError('non-finite impact input')
        if not np.isfinite(time) or not np.isfinite(dt) or dt <= 0 or np.any(impulses < 0):
            raise ValueError('invalid impact timing or impulse')
        if not present.any():
            # Most substeps: no hand touches a target. Same result as below.
            self.idle(dt)
            return np.zeros(2, np.float32)
        self.absent = np.where(present, 0., self.absent + dt)
        rearm = ~present & (self.absent >= self.release_seconds)
        self.engaged[rearm] = False
        onset = present & ~self.engaged
        self.impulse[onset] = 0.
        self.age[onset] = 0.
        self.scored[onset] = False
        self.onset_closing[onset] = closing[onset]
        self.onset_advancing[onset] = advancing[onset]
        self.eligible[onset] = ((closing >= self.minimum_closing_speed)
                                & (advancing >= self.minimum_fist_speed)
                                & (time - self.last_score >= self.cooldown_seconds)
                                & bool(both_up))[onset]
        self.engaged |= present
        within = present & (self.age < self.contact_window)
        self.impulse += np.where(within, impulses, 0.)
        for (corner, hand), entry in list(self.open_entry.items()):
            if within[corner, hand]:
                entry['impulse'] = float(self.impulse[corner, hand])
            else:
                del self.open_entry[corner, hand]
        self.age += present * dt
        events = (within & self.eligible & ~self.scored
                  & (self.impulse >= self.minimum_impulse) & bool(both_up))
        self.scored |= events
        self.last_score[events] = time
        for corner, hand in zip(*np.nonzero(events)):
            entry = dict(time=float(time), corner=int(corner), hand=int(hand),
                         closing=float(self.onset_closing[corner, hand]),
                         advancing=float(self.onset_advancing[corner, hand]),
                         impulse=float(self.impulse[corner, hand]))
            self.log.append(entry)
            self.open_entry[int(corner), int(hand)] = entry
        return events.sum(axis=1).astype(np.float32)
