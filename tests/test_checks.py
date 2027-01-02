"""Each check must pass on correct input and fail on input that was broken on purpose."""
import itertools

import numpy as np
import pytest

import seascanlearn as sl
from seascanlearn.pairs import candidates


@pytest.fixture
def views():
    rng = np.random.default_rng(0)
    place = rng.uniform(0, 5000, (150, 2))
    row = [(p, q) for p in range(150) for q in rng.choice(12, 3, replace=False)]
    p, line = np.array(row).T
    n = len(p)
    return sl.Views(p, line, rng.integers(0, 2, n), place[p], rng.uniform(20, 90, n), rng.uniform(5, 15, n),
                    rng.choice([0., 180.], n), rng.choice([75, 100], n), (p % 3))


def run(views, policy, draw=None):
    rng, audit = np.random.default_rng(1), sl.PairAudit(views, policy)
    for a, b in sl.second_pass_pairs(views):
        try:
            audit.add(a, b, sl.sample_partner(views, a, b, draw or policy, rng))
        except LookupError:
            pass
    return audit


@pytest.mark.parametrize("policy", sl.POLICIES)
def test_policy_delivers_what_it_promises(views, policy):
    s = run(views, policy).verify()
    assert s["pairs"] > 10


@pytest.mark.parametrize("asked,drawn", [("same_view", "second_pass"), ("second_pass", "same_view"),
                                         ("second_pass", "same_habitat"), ("same_habitat", "wrong_place"),
                                         ("wrong_place", "second_pass")])
def test_miscoded_arm_is_caught(views, asked, drawn):
    """First case: a mistake that really happened, a 'same pass' arm that silently used second passes."""
    with pytest.raises(AssertionError, match="promised"):
        run(views, asked, drawn).verify()


def test_one_wrong_pair_among_many_is_caught(views):
    audit = run(views, "same_view")
    a, b = sl.second_pass_pairs(views)[0]
    audit.add(a, b, b)
    with pytest.raises(AssertionError):
        audit.verify()


def test_empty_audit_is_not_a_pass(views):
    with pytest.raises(AssertionError):
        sl.PairAudit(views, "same_view").verify()


def test_second_pass_pairs_match_brute_force(views):
    want = {frozenset(q) for q in itertools.combinations(range(len(views)), 2)
            if views.block[q[0]] == views.block[q[1]] and views.line[q[0]] != views.line[q[1]]}
    got = [frozenset(q.tolist()) for q in sl.second_pass_pairs(views)]
    assert set(got) == want and len(got) == len(want)


def test_matched_partner_keeps_the_viewing_conditions(views):
    n = 0
    for a, b in sl.second_pass_pairs(views):
        c = candidates(views, a, b, "same_habitat_matched")
        n += len(c)
        assert (np.abs(views.range_m[c] - views.range_m[b]) <= 5).all() and (views.setting[c] == views.setting[b]).all()
        assert (np.abs(views.altitude_m[c] - views.altitude_m[b]) <= 1).all() and (views.side[c] == views.side[b]).all()
        assert (views.look_deg[c] == views.look_deg[b]).all() and (views.block[c] != views.block[a]).all()
    assert n


def test_split_distance():
    a, b = np.array([[0., 0], [100, 0]]), np.array([[700., 0], [900, 0]])
    assert sl.check_separation(a, b, 500) == 600
    with pytest.raises(sl.LeakageError):
        sl.check_separation(np.vstack([a, [[650., 0]]]), b, 500)


def test_budget_is_exact_and_repeatable():
    rng = np.random.default_rng(0)
    cell, block = rng.permutation(5000), np.repeat(np.arange(25), 200)
    i = sl.draw_budget(cell, block, 1000, 10, 3)
    assert len(np.unique(i)) == 1000 and np.unique(block[i], return_counts=True)[1].tolist() == [100] * 10
    o = rng.permutation(5000)                                   # another storage order, same labels
    assert set(cell[i]) == set(cell[o][sl.draw_budget(cell[o], block[o], 1000, 10, 3)])


def test_budget_refuses_to_come_up_short():
    with pytest.raises(ValueError, match="blocks hold"):
        sl.draw_budget(np.arange(900), np.repeat(np.arange(10), 90), 1000, 10, 0)
    with pytest.raises(ValueError, match="repeat"):
        sl.draw_budget(np.zeros(1000, int), np.repeat(np.arange(10), 100), 1000, 10, 0)


def test_class_map():
    three = sl.ClassMap("three", ("sediment", "maerl", "rock"), {1: "sediment", 2: "sediment", 5: "maerl", 7: "rock", 9: None})
    assert three.apply([1, 2, 5, 7, 9]).tolist() == [0, 0, 1, 2, -1]
    with pytest.raises(KeyError):
        three.apply([1, 4])
    with pytest.raises(ValueError):
        sl.ClassMap("bad", ("sand",), {1: "mud"})


def test_mask_ignores_empty_pixels():
    f, w = np.ones((2, 3, 4, 4)), np.zeros((2, 4, 4))
    w[:, :2] = 1
    f[:, :, 2:] = np.nan                                         # whatever sits in empty pixels must not matter
    assert np.allclose(sl.masked_mean(f, w), 1)
    with pytest.raises(ValueError):
        sl.masked_mean(f, np.zeros((2, 4, 4)))


def test_scores_match_their_definitions():
    rng = np.random.default_rng(0)
    y, s = rng.random(300) < .2, np.round(rng.random(300), 1)     # many ties
    d = s[y][:, None] - s[~y][None]
    assert sl.auroc(y, s) == pytest.approx((d > 0).mean() + (d == 0).mean() / 2)
    ap, before = 0, 0
    for t in np.unique(s)[::-1]:
        k = s >= t
        ap += ((y & k).sum() - before) / y.sum() * (y & k).sum() / k.sum()
        before = (y & k).sum()
    assert sl.average_precision(y, s) == pytest.approx(ap)
    assert np.isnan(sl.auroc(np.ones(3), [1, 2, 3])) and np.isnan(sl.average_precision(np.zeros(3), [1, 2, 3]))
    cm = sl.confusion([0, 0, 1, 2], [0, 1, 1, 0], 3)
    assert sl.macro_f1(cm) == pytest.approx((.5 + 2 / 3 + 0) / 3)
    assert sl.nll([0, 1], [[1, 0], [.5, .5]]) == pytest.approx(np.log(2) / 2, abs=1e-5)


def test_cache_refuses_another_experiment(tmp_path):
    def e(**k):
        return sl.Experiment("C", "second_pass", {"a.npz": "1"}, dict(seed=0, steps=2000) | k)
    f = tmp_path / "x.npz"
    sl.save_cached(f, e(), score=np.array([.5]))
    assert sl.load_cached(f, e())["score"][0] == .5
    with pytest.raises(sl.CacheError):
        sl.load_cached(f, e(seed=1))
    np.savez(f, score=np.array([.5]))                             # old file without identity
    with pytest.raises(sl.CacheError):
        sl.load_cached(f, e())


def test_record_needs_every_check(tmp_path):
    e = sl.Experiment("C", "second_pass", {}, {}, dict(pair_identity="ok"))
    with pytest.raises(AssertionError, match="spatial_leakage"):
        e.write(tmp_path / "e.json")


NAN = float("nan")


@pytest.mark.parametrize("call", [
    lambda: sl.check_separation([[0, 0], [NAN, 0]], [[0, 0]], 10),            # overlap hidden by one missing position
    lambda: sl.check_separation([[0, 0]], [[np.inf, 0]], 10),
    lambda: sl.check_separation([[0, 0]], [[0, 0]], NAN),
    lambda: sl.draw_budget([1], [1], 0, 1, 0),
    lambda: sl.nll([-1], [[.1, .9]]),                                         # -1 would pick the last class
    lambda: sl.nll([0], [[.1, .9], [.5, .5]]),
    lambda: sl.nll([0], [[NAN, .9]]),
    lambda: sl.nll([0], [[-1, 2]]),
    lambda: sl.auroc([1, 0, 1], [.1, NAN, .3]),
    lambda: sl.average_precision([1, 0, 1], [.1, NAN, .3]),                   # used to give a perfect 1.0
    lambda: sl.auroc([-1, 0, 1], [.9, .1, .3]),
    lambda: sl.confusion([0], [0, 1], 2),
    lambda: sl.confusion([.9], [1], 2),
    lambda: sl.confusion([], [], 2),
    lambda: sl.macro_f1(np.zeros((2, 2))),
    lambda: sl.macro_f1([[2, -1], [0, 1]]),                                   # used to give 1.67
    lambda: sl.macro_f1(np.ones((2, 3))),
    lambda: sl.masked_mean(np.ones((1, 1, 1, 2)), np.array([[[1, NAN]]])),
    lambda: sl.masked_mean(np.ones((1, 1, 1, 2)), np.array([[[2, -1]]])),
    lambda: sl.masked_mean(np.full((1, 1, 1, 2), NAN), np.ones((1, 1, 2))),
])
def test_bad_numbers_are_refused(call):
    """Every one of these returned a number, or NaN, without complaint in the first version."""
    with pytest.raises(ValueError):
        call()


def two_places(**change):
    """Rows 0 and 1: one place from two lines. Row 2: 500 m away on a third line, seen like row 1 except for what is changed."""
    alike = dict(side=0, range_m=20.0, altitude_m=10.0, look_deg=90.0, setting=50, habitat=3)
    columns = {k: np.array([v, v, change.get(k, v)]) for k, v in alike.items()}
    return sl.Views(block=np.array([0, 0, 1]), line=np.array([0, 1, 2]), xy=np.array([[0, 0], [0, 0], [500, 0]]), **columns)


@pytest.mark.parametrize("change", [{}, dict(side=1), dict(range_m=50.0), dict(altitude_m=12.0), dict(look_deg=270.0),
                                    dict(setting=100)])
def test_audit_checks_the_viewing_conditions(change):
    """The first version accepted every one of these as a matched pair."""
    audit = sl.PairAudit(two_places(**change), "same_habitat_matched")
    audit.add(0, 1, 2)
    if change:
        with pytest.raises(AssertionError, match="not allowed"):
            audit.verify()
    else:
        assert audit.verify()["pairs"] == 1


def views_of(xy, block, line, **more):
    one = np.ones(len(xy))
    return sl.Views(**dict(block=np.array(block), line=np.array(line), side=one, xy=xy, range_m=one, altitude_m=one,
                           look_deg=one, setting=one) | more)


def test_audit_checks_the_very_row_of_the_same_view():
    audit = sl.PairAudit(views_of(np.zeros((3, 2)), [0, 0, 0], [0, 0, 1], side=np.array([0, 1, 0])), "same_view")
    audit.add(0, 2, 1)                                          # same block and line, but the other side
    with pytest.raises(AssertionError, match="not allowed"):
        audit.verify()


def test_short_integers_do_not_wrap_around():
    v = views_of(np.array([[1, 0], [1, 0], [0, 0]], np.uint16), [0, 0, 1], [0, 1, 2], look_deg=np.array([10, 10, 200], np.uint8))
    assert len(candidates(v, 0, 1, "wrong_place")) == 0         # 1 m away, 65535 m in unsigned 16-bit numbers
    assert sl.pairs.look_difference(v, 0, 2) == 170


@pytest.mark.parametrize("call", [
    lambda: sl.masked_mean(np.ones((1, 2, 2, 2, 3)), np.ones((1, 2, 2, 3))),  # used to return one row per column
    lambda: sl.masked_mean(np.ones((2, 3, 4)), np.ones((2, 4))),
    lambda: sl.draw_budget([0, 1], [0, 0, 0, 0], 2, 1, 0),                    # the surplus blocks were ignored
    lambda: sl.draw_budget(np.arange(20), np.repeat([0, 1], 10), 5, 2, 0),    # 2 x 2 is not 5
    lambda: sl.check_separation([[0, 0, 0]], [[10, 0, 100]], 5),              # the third column was ignored
    lambda: sl.check_separation([[0, 0]], [[0, 0]], -5),
    lambda: views_of(np.zeros((2, 2)), [[0], [0]], [0, 1]),
])
def test_wrong_shapes_are_refused(call):
    """Found by a reader of the code. All but the second and the fourth returned a result without complaint."""
    with pytest.raises(ValueError):
        call()


def test_lists_work_like_arrays():
    """A list of lines compared with one line gave a single True, and the line of row a itself was allowed."""
    column = dict(range_m=[20] * 4, altitude_m=[10] * 4, look_deg=[0] * 4)
    v = sl.Views(block=[0, 0, 1, 1], line=[0, 1, 0, 1], side=[0] * 4, setting=[50] * 4, habitat=[1] * 4,
                 xy=[[0, 0], [0, 0], [500, 0], [500, 0]], **column)
    for policy in ("wrong_place", "same_habitat_matched"):
        assert candidates(v, 0, 1, policy).tolist() == [3]
    assert sl.second_pass_pairs(v).tolist() == [[0, 1], [2, 3]]


def test_look_direction_passes_north():
    v = views_of(np.array([[0, 0], [0, 0], [500, 0]]), [0, 0, 1], [0, 1, 2], look_deg=[5, 5, 355], habitat=[1, 1, 1])
    assert candidates(v, 0, 1, "same_habitat_matched").tolist() == [2]


def test_two_unknown_habitats_are_not_the_same():
    v = views_of(np.array([[0, 0], [0, 0], [500, 0]]), [0, 0, 1], [0, 1, 2], habitat=[-1, -1, -1])
    assert not len(candidates(v, 0, 1, "same_habitat"))


@pytest.mark.parametrize("change", [dict(name="D"), dict(pair_policy="same_view"), dict(data={"a.npz": "2"}),
                                    dict(settings={"seed": 1})])
def test_everything_in_the_record_changes_the_key(change):
    same = dict(name="C", pair_policy="second_pass", data={"a.npz": "1"}, settings={"seed": 0})
    assert sl.Experiment(**same).key() == sl.Experiment(**same).key() != sl.Experiment(**same | change).key()


def test_number_keys_are_refused():
    with pytest.raises(TypeError, match="text"):                  # {1: "rock"} and {"1": "rock"} had one key
        sl.Experiment("C", "second_pass", {}, {"classes": [{1: "rock"}]}).key()


def test_cache_uses_the_very_path_and_survives_a_failed_write(tmp_path):
    e, f = sl.Experiment("C", "second_pass", {}, {}), tmp_path / "cache"
    sl.save_cached(f, e, score=np.array([.5]))

    class Broken:
        def __array__(self, *a, **k):
            raise RuntimeError("stopped halfway")
    with pytest.raises(RuntimeError):
        sl.save_cached(f, e, score=np.array([.7]), other=Broken())
    assert sl.load_cached(f, e)["score"][0] == .5 and [p.name for p in tmp_path.iterdir()] == ["cache"]
