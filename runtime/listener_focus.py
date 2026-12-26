"""Estimate a fixation on the other person's face from *completed* microphone hops."""
import math


class ListenerFocus:
    """A change of interest needs evidence. A stationary input cannot start a scan.

    Offsets use the same eye spacing and mouth position as SpeakingGaze. Return
    a named point in the partner's plane, never a rotation of either eyeball.
    """
    def __init__(self):
        self.point = (0., 0.)
        self.side = 0.
        self.quiet = 0
        self.dwell = 0
        self.interest = 0.
        self.support = 0
        self.hold = 0
        self.level = 0.
        self.read_lips = False
        self.heard = 0.
        self.aside = False

    def _look(self, x, y, hold):
        self.point = (x, y)
        self.dwell = 0
        self.hold = hold
        self.interest = 0.

    def observe(self, features, evidence, cue):
        # One step per completed 30 Hz observation, never per network packet.
        self.dwell += 1
        self.quiet = 0 if evidence else self.quiet + 1
        accent = features[64] - self.level
        self.level += .18 * (features[64] - self.level) if evidence else -.25 * self.level
        if self.quiet >= 5:
            self.read_lips = False
        if evidence:
            self.support = min(30, self.support + 1)
            self.interest += evidence
            self.heard = min(105., self.heard + evidence)
            if not self.side:
                # The first accented syllable, not an identifier or the wall clock.
                self.side = math.copysign(1., features[65])
        else:
            self.interest *= .90
        if cue is not None and self.support >= 3 and self.quiet < 30:
            # A confirmed change can preempt a fixation. Do not interpret the
            # other person's valence as the actor's own emotion.
            self.heard = 0.
            self.aside = False
            if cue[1] < -.25:
                self._look(self.side * 56., -86., 17)
            elif cue[1] > .25:
                self._look(-self.side * 31., 0., 20)
            else:
                self._look(0., 0., 14)
        if self.dwell < self.hold:
            return
        if self.aside:
            self.aside = False
            self._look(self.side * 31., 0., 15)
            return
        if 5 <= self.quiet <= 8 and self.heard >= 66.:
            # A break in a sustained, varying voice offers a moment to look
            # away. The timing is in heard speech, never total elapsed time.
            # A small off-face target uses the same two-eye solve. The neck
            # joins only if the fixation survives the next cue.
            load = (self.heard - 66.) / 39.
            self._look(self.side * (118. + 24. * load), -98. - 42. * load, round(11 + 6 * load))
            self.heard = 0.
            self.aside = True
            return
        if self.quiet >= 24:
            self.support = 0
            self.interest = self.side = self.heard = 0.
            if self.point != (0., 0.):
                self._look(0., 0., 9)
        elif self.quiet >= 5 and self.point[1] < 0.:
            # A gap offers the floor back to the other speaker's eyes.
            self._look(-self.side * 31., 0., 13)
        elif evidence and self.support >= 5:
            if self.point == (0., 0.) and self.interest >= 4.:
                self._look(self.side * 31., 0., 16)
            elif (not self.read_lips and self.point[1] == 0. and self.interest >= 7.
                  and accent > .18 and features[64] > .42):
                self._look(0., -70., 10)
                self.read_lips = True
            elif self.point[1] < 0. and self.interest >= 5.:
                self.side *= -1.
                self._look(self.side * 31., 0., 20)
