"""Red-light rule and a mock traffic signal."""


class MockSignal:
    """Stand-in for the real controller signal. Use cycle=(red_s, green_s) or toggle() by hand."""

    def __init__(self, cycle=None, start_red=False):
        self.cycle, self.red = cycle, start_red

    def is_red(self, t):
        if self.cycle:
            red_s, green_s = self.cycle
            return (t % (red_s + green_s)) < red_s
        return self.red

    def toggle(self):
        self.red = not self.red


class RedLightRule:
    """Flags a tracked vehicle that crosses the stop line while the signal is red.

    The line is drawn left to right. By default traffic moving DOWN the screen
    (towards the camera) is checked; use flip=True for traffic moving up.
    """

    def __init__(self, a, b, flip=False):
        self.a, self.b = sorted([tuple(a), tuple(b)])  # a = left point
        self.flip = flip
        self.prev, self.flagged = {}, set()

    def _side(self, p):
        (ax, ay), (bx, by) = self.a, self.b
        s = (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)
        return -s if self.flip else s

    def check(self, tracks, is_red):
        violations = []
        for t in tracks:
            s = self._side(t.point)
            p = self.prev.get(t.id)
            if p is not None and p < 0 <= s and is_red and t.id not in self.flagged:
                self.flagged.add(t.id)
                violations.append(t)
            self.prev[t.id] = s
        return violations
