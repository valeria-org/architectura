#!/usr/bin/env python3
"""Finite Arm DDI0617 A.a §B1.4 and C1 litmus checks.

Ordinary explicit byte RF/CO/FR and same-location local edges use the current
Arm A64 ObservationCandidate inputs. There are no tags, SCA classes, unknown
reads-from choices, page walks, observers other than PEs, or incomplete
histories. A graph ranks the selected execution; it does not search for a
new explanation or run the Rust implementation.
"""

from dataclasses import dataclass
from itertools import combinations

from z3 import Int, Solver, sat, unsat


@dataclass(frozen=True)
class Event:
    pe: int | None
    instruction: int
    address: int
    write: bool
    value: int


def init(address):
    return Event(None, 0, address, True, 0)


def read(pe, instruction, address, value=0):
    return Event(pe, instruction, address, False, value)


def write(pe, instruction, address, value=1):
    return Event(pe, instruction, address, True, value)


def precedes(first, second):
    return first.pe is not None and first.pe == second.pe and first.instruction < second.instruction


def project(events, co, rf, spans, local=()):
    """Return ordinary edges, local commit edges, and each TOB witness row."""
    expected_writes = {key for key, event in events.items() if event.write}
    expected_reads = set(events) - expected_writes
    assert len(set(co)) == len(co) and set(co) == expected_writes
    assert set(rf) == expected_reads
    rank = {event: index for index, event in enumerate(co)}
    observed = set()
    ordinary = set(local)
    for first, second in combinations(co, 2):
        a, b = events[first], events[second]
        if a.address != b.address:
            continue
        assert not precedes(b, a), 'coherence reverses local writes'
        if a.pe != b.pe:
            observed.add((first, second))
        elif precedes(a, b):
            ordinary.add((first, second))
    for receiver, source in rf.items():
        a, b = events[source], events[receiver]
        assert a.write and a.address == b.address and a.value == b.value
        assert not precedes(b, a), 'reads from a future local write'
        if a.pe != b.pe:
            observed.add((source, receiver))
        for name in co:
            write_event = events[name]
            if write_event.address != b.address:
                continue
            if precedes(b, write_event):
                ordinary.add((receiver, name))
            if rank[name] > rank[source]:
                assert not precedes(write_event, b), 'reads from before a local write'
                if b.pe != write_event.pe:
                    observed.add((receiver, name))
                    # Current ObservationCandidate explicit hazard. A local
                    # read earlier than receiver also precedes a later write
                    # receiver missed at the same location.
                    for earlier in rf:
                        if events[earlier].address == b.address and precedes(events[earlier], b):
                            ordinary.add((earlier, name))
    ordinary |= observed

    membership = {}
    members = {index: set() for index, _ in enumerate(spans)}
    for event, point in events.items():
        for index, (pe, start, end) in enumerate(spans):
            if point.pe == pe and start < point.instruction < end:
                assert event not in membership
                membership[event] = index
                members[index].add(event)
    boundary = set()
    for source, a in events.items():
        for target, b in events.items():
            if not precedes(a, b):
                continue
            if membership.get(source) != membership.get(target):
                boundary.add((source, target))
            if any(a.pe == pe and a.instruction < start and end < b.instruction
                   for pe, start, end in spans):
                boundary.add((source, target))

    expanded = set()
    for pair in observed:
        source, target = pair
        if events[source].pe is None or events[target].pe is None:
            continue
        if source in membership:
            transaction = membership[source]
            expanded.update(((event, target), 'source', transaction, pair)
                            for event in members[transaction])
        if target in membership:
            transaction = membership[target]
            expanded.update(((source, event), 'target', transaction, pair)
                            for event in members[transaction])
    return ordinary, boundary, expanded


def order_exists(events, pairs):
    rank = {key: Int(f'{key}_rank') for key in events}
    solver = Solver()
    solver.add(*(rank[first] < rank[second] for first, second in sorted(pairs)))
    answer = solver.check()
    assert answer in (sat, unsat), answer
    return answer == sat


def check(name, events, co, rf, spans, expected, local=()):
    ordinary, boundary, expanded = project(events, co, rf, spans, local)
    with_boundary = ordinary | boundary
    with_observations = with_boundary | {edge for edge, *_ in expanded}
    verdict = (
        'ordinary-invalid' if not order_exists(events, ordinary) else
        'commit-boundary-cycle' if not order_exists(events, with_boundary) else
        'transactional-observation-cycle' if not order_exists(events, with_observations) else
        'consistent'
    )
    assert verdict == expected, (name, verdict, ordinary, boundary, expanded)
    print(f'{name}: {verdict}')
    return ordinary, boundary, expanded


def main():
    x, y = 0x8000, 0x8001
    assert x // 64 == y // 64
    remote_span = [(0, 1, 3)]
    ordinary, _, expansion = check(
        'distinct bytes in a changed reservation granule',
        {'X0': init(x), 'Y0': init(y), 'TX': read(0, 2, x), 'WY': write(1, 1, y)},
        ['X0', 'Y0', 'WY'], {'TX': 'X0'}, remote_span, 'consistent',
    )
    assert ('TX', 'WY') not in ordinary and not expansion
    ordinary, _, expansion = check(
        'same byte, old read before remote store is consistent',
        {'X0': init(x), 'TX': read(0, 2, x), 'WX': write(1, 1, x)},
        ['X0', 'WX'], {'TX': 'X0'}, remote_span, 'consistent',
    )
    assert ('TX', 'WX') in ordinary
    assert (('TX', 'WX'), 'source', 0, ('TX', 'WX')) in expansion

    ordinary, _, expansion = check(
        'C1.2.1 outside read of overwritten transactional byte',
        {'X0': init(x), 'EARLY': write(0, 2, x, 0x55), 'LAST': write(0, 3, x, 0x66), 'RX': read(1, 1, x, 0x55)},
        ['X0', 'EARLY', 'LAST'], {'RX': 'EARLY'}, [(0, 1, 4)], 'transactional-observation-cycle',
    )
    assert (('LAST', 'RX'), 'source', 0, ('EARLY', 'RX')) in expansion
    assert (('RX', 'EARLY'), 'target', 0, ('RX', 'LAST')) in expansion
    assert ('EARLY', 'RX') in ordinary
    assert (('EARLY', 'RX'), 'source', 0, ('EARLY', 'RX')) in expansion
    check(
        'C1.2.1 outside read of final transactional byte',
        {'X0': init(x), 'EARLY': write(0, 2, x, 0x55), 'LAST': write(0, 3, x, 0x66), 'RX': read(1, 1, x, 0x66)},
        ['X0', 'EARLY', 'LAST'], {'RX': 'LAST'}, [(0, 1, 4)], 'consistent',
    )
    check(
        'C1.2.2 repeated transactional reads straddling a peer write',
        {'X0': init(x), 'R1': read(0, 2, x), 'R2': read(0, 3, x, 1), 'WX': write(1, 1, x)},
        ['X0', 'WX'], {'R1': 'X0', 'R2': 'WX'}, [(0, 1, 4)], 'transactional-observation-cycle',
    )
    check(
        'C1.2.2 load forwards its own transactional write',
        {'X0': init(x), 'WX': write(0, 2, x), 'RX': read(0, 3, x, 1)},
        ['X0', 'WX'], {'RX': 'WX'}, [(0, 1, 4)], 'consistent',
    )

    store_buffering = {'X0': init(x), 'Y0': init(y), 'WX': write(0, 2, x),
                       'WY': write(1, 2, y), 'RY': read(0, 5, y), 'RX': read(1, 5, x)}
    writes, reads = ['X0', 'Y0', 'WX', 'WY'], {'RY': 'Y0', 'RX': 'X0'}
    _, boundary, expansion = check(
        'C1.3.1 empty commits with two initial reads',
        store_buffering, writes, reads, [(0, 3, 4), (1, 3, 4)], 'commit-boundary-cycle',
    )
    assert boundary == {('WX', 'RY'), ('WY', 'RX')} and not expansion
    ordinary, _, expansion = check(
        'C1.3.1 nonempty commit-boundary cycle with coincident direct and lifted pairs',
        store_buffering, writes, reads, [(0, 1, 3), (1, 1, 3)], 'commit-boundary-cycle',
    )
    assert ('RX', 'WX') in ordinary
    assert (('RX', 'WX'), 'target', 0, ('RX', 'WX')) in expansion
    check(
        'pre-existing ordinary cycle does not become a TME witness',
        store_buffering, writes, reads, [(0, 1, 3), (1, 1, 3)], 'ordinary-invalid',
        local=(('WX', 'RY'), ('WY', 'RX')),
    )

    _, _, expansion = check(
        'one seed lifts each endpoint independently without a two-sided product',
        {'X0': init(x), 'Y0': init(y), 'AX': write(0, 2, x), 'AY': read(0, 3, y),
         'BX': read(1, 2, x, 1), 'BY': read(1, 3, y)},
        ['X0', 'Y0', 'AX'], {'AY': 'Y0', 'BX': 'AX', 'BY': 'Y0'},
        [(0, 1, 4), (1, 1, 4)], 'consistent',
    )
    assert (('AY', 'BX'), 'source', 0, ('AX', 'BX')) in expansion
    assert (('AX', 'BY'), 'target', 1, ('AX', 'BX')) in expansion
    assert not any(edge == ('AY', 'BY') for edge, *_ in expansion)

    check(
        'C1.3.2 publication through committed data with a reader dependency',
        {'X0': init(x), 'F0': init(y), 'DATA': write(0, 2, x), 'PUB': write(0, 5, y),
         'SEEN': read(1, 1, y, 1), 'OLD': read(1, 2, x)},
        ['X0', 'F0', 'DATA', 'PUB'], {'SEEN': 'PUB', 'OLD': 'X0'},
        [(0, 1, 3)], 'commit-boundary-cycle', local=(('SEEN', 'OLD'),),
    )


if __name__ == '__main__':
    main()
