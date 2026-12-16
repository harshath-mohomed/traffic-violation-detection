import os
import tempfile

from tvd.audit import AuditLog
from tvd.rules import MockSignal, RedLightRule
from tvd.tracker import IouTracker


def car(y_bottom):
    return (100, y_bottom - 40, 160, y_bottom, 1.0, "car")


def drive(rule, red):
    tracker, hits = IouTracker(), []
    for y in range(80, 460, 5):
        hits += rule.check(tracker.update([car(y)]), red)
    return hits


def test_tracker_keeps_id():
    tr, ids = IouTracker(), set()
    for y in range(80, 200, 5):
        ids |= {t.id for t in tr.update([car(y)])}
    assert ids == {1}


def test_red_crossing_flagged_once():
    assert len(drive(RedLightRule((0, 300), (640, 300)), red=True)) == 1


def test_green_crossing_ignored():
    assert drive(RedLightRule((0, 300), (640, 300)), red=False) == []


def test_wrong_direction_ignored_unless_flipped():
    tracker, rule, hits = IouTracker(), RedLightRule((0, 300), (640, 300)), []
    for y in range(450, 80, -5):   # driving up the screen
        hits += rule.check(tracker.update([car(y)]), True)
    assert hits == []
    tracker, rule = IouTracker(), RedLightRule((0, 300), (640, 300), flip=True)
    for y in range(450, 80, -5):
        hits += rule.check(tracker.update([car(y)]), True)
    assert len(hits) == 1


def test_signal_cycle():
    s = MockSignal(cycle=(4, 4))
    assert s.is_red(1) and not s.is_red(5) and s.is_red(9)


def test_audit_chain_detects_tampering():
    path = os.path.join(tempfile.mkdtemp(), "a.jsonl")
    log = AuditLog(path)
    log.log("start")
    log.log("violation", track=1)
    log.log("stop")
    assert AuditLog.verify(path)
    lines = open(path).read().replace('"track": 1', '"track": 2')
    open(path, "w").write(lines)
    assert not AuditLog.verify(path)
