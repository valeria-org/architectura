"""Check fixed shared TME schedules using Arm DDI0617 A.a §B1.4 and C1."""
from arm64_tme_ordering import check, init, order_exists, project, read, write


def main():
    x, y = 0x8000, 0x8001

    check('runtime grouped forwarding and publication', {
        'IX': init(x), 'IY': init(y),
        'EARLY': write(0, 1, x, 0x31), 'Y': write(0, 3, y, 0x32), 'LAST': write(0, 4, x, 0x44),
        'OWN': read(0, 6, x, 0x44),
        'PRE_X': read(1, 0, x), 'PRE_Y': read(1, 1, y),
        'POST_X': read(1, 2, x, 0x44), 'POST_Y': read(1, 3, y, 0x32),
    }, ['IX', 'IY', 'EARLY', 'Y', 'LAST'],
        {'OWN': 'LAST', 'PRE_X': 'IX', 'PRE_Y': 'IY', 'POST_X': 'LAST', 'POST_Y': 'Y'},
        [(0, 0, 7)], 'consistent')
    for value in [0x66, 0]:
        check(f'runtime repeated read with peer byte value {value:#x}', {
            'IX': init(x), 'R0': read(0, 1, x), 'R1': read(0, 2, x, value), 'P1': write(1, 0, x, value),
        }, ['IX', 'P1'], {'R0': 'IX', 'R1': 'P1'}, [(0, 0, 3)], 'transactional-observation-cycle')
    check('runtime read-old then overwrite a changed byte', {
        'IX': init(x), 'R': read(0, 1, x), 'PEER': write(1, 0, x, 0x66), 'OWN': write(0, 2, x, 0x31),
    }, ['IX', 'PEER', 'OWN'], {'R': 'IX'}, [(0, 0, 3)], 'transactional-observation-cycle')
    for location in [x, y]:
        check(f'runtime non-conflicting update at {location:#x}', {
            'IX': init(x), 'IY': init(y), 'R': read(0, 1, x), 'W': write(1, 0, location, 0x66),
        }, ['IX', 'IY', 'W'], {'R': 'IX'}, [(0, 0, 2)], 'consistent')
    check('runtime two overlapping tentative transactions', {
        'IX': init(x), 'P0': write(0, 1, x, 0x31), 'P1': read(1, 1, x),
    }, ['IX', 'P0'], {'P1': 'IX'}, [(0, 0, 2), (1, 0, 2)], 'consistent')
    _, boundaries, tob = check('runtime empty transaction between effects', {
        'IX': init(x), 'IY': init(y), 'W': write(0, 0, x, 0x31), 'R': read(0, 3, y),
    }, ['IX', 'IY', 'W'], {'R': 'IY'}, [(0, 1, 2)], 'consistent')
    assert ('W', 'R') in boundaries and not tob

    # Fixed but deliberately synthetic witnesses for the disposition rule. The
    # owned live-latest execution path cannot already contain an event after its
    # own empty TCOMMIT while that TCOMMIT is still being prepared.
    def disposition(is_outer, events, relations):
        ordinary, boundaries, expansions = relations
        if any(not order_exists(events, edges) for edges in (
            ordinary, ordinary | boundaries, ordinary | boundaries | {edge for edge, *_ in expansions},
        )):
            return 'MEM' if is_outer else 'host ordering error'
        return 'accepted'


    sb = {
        'X0': init(x), 'Y0': init(y), 'WX': write(0, 0, x), 'WY': write(1, 0, y),
        'RY': read(0, 3, y), 'RX': read(1, 3, x),
    }
    co, rf = ['X0', 'Y0', 'WX', 'WY'], {'RY': 'Y0', 'RX': 'X0'}
    prior = check('prior witness with one empty interval', sb, co, rf, [(0, 1, 2)], 'consistent')
    empty_cycle = check('same fixed witness plus a second empty interval', sb, co, rf,
                        [(0, 1, 2), (1, 1, 2)], 'commit-boundary-cycle')
    assert prior[0] == empty_cycle[0] and not prior[2] and not empty_cycle[2]
    assert empty_cycle[1] - prior[1] == {('WY', 'RX')}
    assert disposition(True, sb, empty_cycle) == 'MEM'
    assert disposition(False, sb, empty_cycle) == 'host ordering error'

    store_then_tx = {
        'X0': init(x), 'Y0': init(y), 'WX': write(0, 1, x), 'WY': write(1, 0, y),
        'RY': read(0, 3, y), 'RX': read(1, 3, x),
    }
    store_prior = {name: event for name, event in store_then_tx.items() if name != 'RX'}
    ordinary_causes = (('WX', 'RY'), ('WY', 'RX'))
    check('accepted prior witness with the first ordinary barrier', store_prior, co,
          {'RY': 'Y0'}, [], 'consistent', local=ordinary_causes[:1])
    ordinary_cycle = check('fixed outer candidate adds an ordinary ordered-before cycle', store_then_tx,
                           co, rf, [(1, 1, 4)], 'ordinary-invalid', local=ordinary_causes)
    assert disposition(True, store_then_tx, ordinary_cycle) == 'MEM'
    assert disposition(False, store_then_tx, ordinary_cycle) == 'host ordering error'

    try:
        project({'X0': init(x), 'OWN': write(0, 1, x), 'BAD': read(0, 2, x)},
                           ['X0', 'OWN'], {'BAD': 'X0'}, [(0, 0, 3)])
    except AssertionError as error:
        assert str(error) == 'reads from before a local write'
        print('inconsistent same-PE read source: host error, no ordered-before cycle verdict')
    else:
        raise AssertionError('inconsistent same-PE read source unexpectedly admitted')


if __name__ == '__main__':
    main()
