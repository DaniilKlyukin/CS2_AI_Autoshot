from src.domain.mouse_compensation import MouseAccumulator


def test_injected_events_ignored_by_default():
    acc = MouseAccumulator(ignore_injected=True)
    acc.add(5, 7, None)
    acc.add(-5, -7, 0)
    snap = acc.snapshot()
    assert acc.delta_since(snap) == (0, 0)


def test_physical_events_accumulate_between_snapshots():
    acc = MouseAccumulator(ignore_injected=True)
    snap = acc.snapshot()
    acc.add(10, 20, 0x1234)
    acc.add(-3, -4, 0x1234)
    assert acc.delta_since(snap) == (7, 16)


def test_injected_events_can_be_included():
    acc = MouseAccumulator(ignore_injected=False)
    snap = acc.snapshot()
    acc.add(5, 7, None)
    assert acc.delta_since(snap) == (5, 7)


def test_snapshot_deltas_are_net_and_independent():
    acc = MouseAccumulator()
    acc.add(100, 100, 0x1)
    snap = acc.snapshot()
    acc.add(-30, 10, 0x1)
    acc.add(5, -5, 0x1)
    assert acc.delta_since(snap) == (-25, 5)
    assert acc.delta_since(snap) == (-25, 5)
