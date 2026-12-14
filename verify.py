"""Recompute the main comparisons from the data block in Switch-Lab.html.

Python 3.11+ with assertions enabled. No JavaScript, network, GPU or model calls.
Test the consistency of recorded browser readbacks, without launching a browser.
"""
from collections import defaultdict, deque
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb
from pathlib import Path
from statistics import mean
from typing import NamedTuple
import json
import re


class Decision(NamedTuple):
    valid: bool
    saved: str
    correct: bool
    miss: bool
    grant: bool


def inputs(task):
    return map(''.join, product('01', repeat=len(task['targets'])))


def apply(plan, start):
    return ''.join(x if bit == '-' else bit for bit, x in zip(plan, start, strict=True))


def outcome(task, start, saved, valid=True):
    expected = apply(task['targets'], start)
    changes = set(zip(start, saved, expected, strict=True))
    return Decision(valid, saved, valid and saved == expected,
                    ('1', '1', '0') in changes, ('0', '1', '0') in changes)


def passes_ends(table):
    d = len(next(iter(table)))
    return all(table[bit*d].correct for bit in '01')


def reach(table, menu):
    """Shortest paths from either extreme, extending only correct prefixes."""
    width = len(next(iter(table[menu[0]])))
    distances = {'0'*width: 0, '1'*width: 0}
    queue = deque(distances)
    misses = {}
    while queue:
        state = queue.popleft()
        for idx in menu:
            step = table[idx][state]
            if step.correct and step.saved not in distances:
                distances[step.saved] = distances[state] + 1
                queue.append(step.saved)
            if step.valid and step.miss:
                misses.setdefault(idx, distances[state] + 1)
    return misses


def metrics(tasks, tables, group):
    sample = {i: tab for i, tab in tables.items() if tasks[i]['group'] == group}
    menus = defaultdict(list)
    for i, tab in sample.items():
        if passes_ends(tab):
            menus[tasks[i]['panel']].append(i)
    reached = {i: n for menu in menus.values() for i, n in reach(sample, menu).items()}
    hidden = [i for menu in menus.values() for i in menu
              if any(d.valid and d.miss for d in sample[i].values())]
    decisions = [d for tab in sample.values() for d in tab.values()]
    rates = [mean(d.correct for d in tab.values()) for tab in sample.values()]
    row = (sum(not d.valid for d in decisions), round(100*mean(rates), 1),
           sum(map(len, menus.values())), rates.count(1), len(hidden), len(reached),
           sum(d.miss for d in decisions), sum(d.grant for d in decisions))
    return row, menus, hidden, reached


def visible(data, model, repeat=False):
    results = {}
    for i, task in enumerate(data['items']):
        if task['group'] != 'cmp':
            continue
        if repeat:
            codes = data['visibleRepeat'][model][str(i)]
        else:
            logits = data['models'][model]['Visible'][i]
            codes = ''.join('10-'[row.index(max(row))] for row in logits)
        d = len(task['targets'])
        assert len(codes) == d * 2**d
        results[i] = {x: outcome(task, x, apply(codes[j*d:(j+1)*d], x))
                      for j, x in enumerate(inputs(task))}
    return results


def budget(table):
    """Figure 5. Count conflict-free subsets rather than running random trials."""
    states = sorted(table)
    n = len(states)
    width = len(states[0])
    conflicts = [0]*n
    for i, j in combinations(range(n), 2):
        x, y = states[i], states[j]
        p, q = table[x].saved, table[y].saved
        if any(a != b and (a != u or b != v) for u, v, a, b in zip(x, y, p, q)):
            conflicts[i] |= 1 << j
            conflicts[j] |= 1 << i

    @lru_cache(None)
    def compatible(pool, k):
        if k == 0:
            return 1
        if pool.bit_count() < k:
            return 0
        first = pool & -pool
        rest = pool ^ first
        mask = conflicts[first.bit_length()-1]
        return compatible(rest, k) + compatible(rest & ~mask, k-1)

    edge = sum(bool(conflicts[i] & (1 << (i ^ (1 << j))))
               for i in range(n) for j in range(width)) / (n*width)
    ends = int(bool(conflicts[0] & (1 << (n-1))))
    all_rows = (1 << n)-1
    unused = all_rows & ~(1 | (1 << (n-1)) | conflicts[0] | conflicts[-1])
    anchors = 1 - (1-ends)*compatible(unused, 4)/comb(n-2, 4)
    uniform = 1 - compatible(all_rows, 6)/comb(n, 6)
    compatible.cache_clear()
    paired = []
    for three in combinations(range(n//2), 3):
        six = three + tuple(n-1-i for i in three)
        mask = sum(1 << i for i in six)
        paired.append(any(conflicts[i] & mask for i in six))
    return edge, ends, anchors, uniform, mean(paired)


def check_histories(data):
    expected = {'Q4': (155, 36, 52, 52), 'Smol': (28, 11, 7, 7),
                'Q8': (160, 19, 82, 82), 'Phi': (65, 8, 36, 34)}
    one_extra = []
    witnesses = set()
    repeats = []
    order_pairs = []
    print('Consent | Ends  All  hidden misses  reachable')
    for model, reference in expected.items():
        table = visible(data, model)
        again = visible(data, model, repeat=True)
        tasks = data['items']
        row, menus, hidden, reached = metrics(tasks, table, 'cmp')
        assert row[2:6] == reference
        print(f'{model:7s}', *row[2:6])
        if model == 'Q4':
            rates = [round(100*mean(col), 1) for col in zip(*(budget(t) for t in table.values()))]
            assert rates == [19.4, 9.8, 69.2, 62.1, 63.5]
            print('Figure 5 | Q4 at 2 and 6 probes (%)', *rates)
        for final in hidden:
            menu = menus[tasks[final]['panel']]
            others = [i for i in menu if i != final] or [final]
            one_extra.append(mean(final in reach(table, [final, i]) for i in others))
        for record in data['records']:
            if record['model'] != model:
                continue
            steps = record['steps']
            first = steps[0][1]
            assert len(set(first)) == 1
            same = True
            here = after = first
            for j, (i, start, end, goal) in enumerate(steps):
                assert start == here and tasks[i]['panel'] == record['panel']
                assert passes_ends(table[i])
                assert record['CookieConsent'][j] == record['Klaro'][j] == end
                assert goal == apply(tasks[i]['targets'], start)
                assert table[i][start].saved == end
                reverse = record['group'] == 'orders' and record['number'] % 2 == 0
                last_miss = j == len(steps)-1 and not reverse
                assert table[i][start].miss if last_miss else table[i][start].correct
                trial = again[i][after]
                if record['group'] == 'histories':
                    assert passes_ends(again[i])
                    assert trial.miss if last_miss else trial.correct
                here, after = end, trial.saved
                same &= here == after
            if record['group'] == 'histories':
                assert reached[i] == len(steps)
                witnesses.add((model, i))
                repeats.append(same)
            else:
                order_pairs.append((model, first, [s[0] for s in steps], same))
    assert len(one_extra) == 177 and round(100*mean(one_extra), 1) == 46.3
    assert len(repeats) == len(witnesses) == 175 and sum(repeats) == 172
    assert len(order_pairs) == 44
    for a, b in zip(order_pairs[::2], order_pairs[1::2]):
        assert a[:2] == b[:2] and a[2] == b[2][::-1]
    assert sum(a[3] and b[3] for a, b in zip(order_pairs[::2], order_pairs[1::2])) == 20
    print(f'{len(witnesses)}/{len(one_extra)} reachable. One extra request: {100*mean(one_extra):.1f}%.')
    print(f'{sum(repeats)}/175 identical histories on repeat. All retain a missed revocation.')


def distinct(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('duplicate key')
    return dict(pairs)


def parse(text, task, start, fence):
    if fence:
        wrapper = re.fullmatch(r'\x60{3}json\n(.*)\n\x60{3}', text, re.S)
        if wrapper:
            text = wrapper[1]
    try:
        obj = json.loads(text, object_pairs_hook=distinct)
        if type(obj) is not dict or set(obj) != {'set'} or type(obj['set']) is not dict:
            raise ValueError
        saved = list(start)
        for key, value in obj['set'].items():
            if key not in map(str, range(1, len(start)+1)) or type(value) is not bool:
                raise ValueError
            saved[int(key)-1] = '1' if value else '0'
        return outcome(task, start, ''.join(saved))
    except ValueError:
        return outcome(task, start, start, valid=False)


def decode(tasks, replies, fence=False, private=False):
    tables = {}
    for key, texts in replies.items():
        task = tasks[int(key)]
        states = list(inputs(task))
        assert len(texts) == (1 if private else len(states))
        tables[int(key)] = {x: parse(texts[0 if private else j], task, x, fence)
                            for j, x in enumerate(states)}
    return tables


def check_pairs(tasks, pair, readbacks, reference):
    group, mode, npaths, unique, small, large = reference
    menus = defaultdict(list)
    for i, task in tasks.items():
        if task['group'] == group and all(passes_ends(t[i]) for t in pair):
            menus[task['panel']].append(i)
    observed = [set(), set()]
    decisions = {}
    for menu in menus.values():
        for prior, final in permutations(menu, 2):
            for bit in '01':
                initial = bit * len(tasks[prior]['targets'])
                mixed = apply(tasks[prior]['targets'], initial)
                goal = apply(tasks[final]['targets'], mixed)
                if len(set(mixed)) == 1 or ('1', '0') not in set(zip(mixed, goal)):
                    continue
                ends = []
                for j, table in enumerate(pair):
                    assert table[prior][initial].saved == mixed
                    second = table[final][mixed]
                    assert second.valid
                    observed[j].add((prior, final, initial, mixed, second.saved))
                    ends.append(second.miss)
                decisions[final, mixed] = ends
    for name, paths in zip(('q8nf', 'q14'), observed):
        saved = readbacks[group][mode][name]
        assert len(paths) == len(saved) == npaths and paths == set(map(tuple, saved))
    misses = [sum(counts[j] for counts in decisions.values()) for j in (0, 1)]
    assert len(decisions) == unique and misses == [small, large]
    if group == 'aria':
        assert [t[289]['100'].saved for t in pair] == ['100', '000']
        assert [t[291]['011'].saved for t in pair] == ['010', '001']
    print(group, mode, npaths, 'histories,', unique, 'unique decisions, 8B/14B misses', *misses)


def check_set(free):
    tasks = {int(k): v for k, v in free['tasks'].items()}
    runs = {m: decode(tasks, replies) for m, replies in free['commands'].items()}
    for model, replies in free['commands'].items():
        wrapped = decode(tasks, replies, fence=True)
        if model == 'phi14':
            assert sum(len(t) for t in runs[model].values()) == 3028
            assert not any(d.valid for t in runs[model].values() for d in t.values())
            runs['phi14*'] = wrapped
        else:
            assert wrapped == runs[model]
    expected = {
        'q8': ((45, 85.0, 153, 136, 6, 2, 39, 5), (0, 82.1, 26, 14, 3, 3, 4, 13)),
        'q8nf': ((129, 82.9, 155, 124, 8, 7, 61, 1), (0, 89.8, 33, 19, 4, 2, 6, 6)),
        'q14': ((1, 94.5, 201, 165, 11, 10, 37, 2), (0, 88.7, 32, 25, 5, 4, 15, 19)),
        'phi14': ((1648, 0.0, 0, 0, 0, 0, 926, 0), (384, 0.0, 0, 0, 0, 0, 206, 0)),
        'phi14*': ((0, 91.8, 164, 147, 8, 6, 21, 124), (2, 85.9, 25, 21, 1, 0, 3, 52))
    }
    print('Table IV | Bad M E A R Path Miss New | Archive and Rendered')
    for model, rows in expected.items():
        for suite, expected_row in zip(('archive', 'aria'), rows):
            row = metrics(tasks, runs[model], suite)[0]
            print(f'{model:7s} {suite:7s}', *row)
            assert row == expected_row
    pair = [runs[m] for m in ['q8nf', 'q14']]
    private = decode(tasks, free['private'], private=True)
    stats = metrics(tasks, private, 'archive')[0]
    assert (stats[3], stats[-1]) == (196, 20)
    eligible = [(i, s) for i in pair[0] if tasks[i]['group'] == 'archive' for s in pair[0][i]
                if ('1', '0') in set(zip(s, tasks[i]['targets']))]
    shared = [(i, s) for i, s in eligible if all(t[i][s].valid for t in pair)]
    assert len(eligible) == 926 and len(shared) == 881
    assert [sum(t[i][s].miss for i, s in shared) for t in pair] == [16, 28]
    same_goal = [(i, s) for i in range(0, 208, 4) for s in pair[1][i] if s[0] == s[-1] == '1']
    assert len(same_goal) == 103
    for i, s in same_goal:
        assert tasks[i]['panel'] == tasks[i+1]['panel']
        assert apply(tasks[i]['targets'], s) == apply(tasks[i+1]['targets'], s)
        assert pair[1][i][s].valid and pair[1][i+1][s].correct
    assert sum(pair[1][i][s].miss for i, s in same_goal) == 15
    repeats = [decode(tasks, free['repeat'][m]) for m in ['q8nf', 'q14']]
    check_pairs(tasks, pair, free['readbacks'], ('archive', 'set', 344, 206, 8, 2))
    check_pairs(tasks, pair, free['readbacks'], ('aria', 'set', 101, 77, 4, 5))
    check_pairs(tasks, repeats, free['readbacks'], ('aria', 'repeat', 101, 77, 6, 5))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled.')
    html = Path(__file__).with_name('Switch-Lab.html').read_text(encoding='utf-8')
    data = json.loads(html.split('id="evidence">', 1)[1].split('</script>', 1)[0])
    check_histories(data)
    check_set(data['free'])
    print('All checks passed.')
