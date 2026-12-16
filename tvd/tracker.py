"""Small IoU tracker. Good enough for a prototype; swap for ByteTrack later."""


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Track:
    def __init__(self, tid, box, label):
        self.id, self.box, self.label = tid, box, label
        self.hits, self.missed = 1, 0

    @property
    def point(self):
        """Bottom-centre of the box, roughly where the vehicle touches the road."""
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, y2)


class IouTracker:
    def __init__(self, iou_thresh=0.3, max_age=15, min_hits=3):
        self.iou_thresh, self.max_age, self.min_hits = iou_thresh, max_age, min_hits
        self.tracks, self._next = [], 1

    def update(self, dets):
        pairs = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(dets):
                v = iou(t.box, d[:4])
                if v >= self.iou_thresh:
                    pairs.append((v, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = self.tracks[ti]
            t.box, t.label = tuple(dets[di][:4]), dets[di][5]
            t.hits += 1
            t.missed = 0
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append(Track(self._next, tuple(d[:4]), d[5]))
                self._next += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        return [t for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]
