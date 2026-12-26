"""Check that the models beat their baselines, and do so without cheating."""
import numpy as np
from ml import recipe_optimization as ro, virtual_metrology as vm, wafer_maps as wm


def test_features_ignore_rotation():
    rng = np.random.default_rng(0)
    image = wm.to_image(wm.make_wafer("scratch", rng))
    turned = np.rot90(image)
    a, b = (wm.features(m[wm.ROW, wm.COL]) for m in (image, turned))
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_wafer_classifier_on_held_out_wafers():
    (x, y), (tx, ty) = wm.make_dataset(300, 0), wm.make_dataset(300, 99)
    f, tf = (np.array([wm.features(w) for w in s]) for s in (x, tx))
    by_feature = wm.classifier().fit(f, y).score(tf, ty)
    assert by_feature > 0.85
    assert by_feature > wm.classifier().fit(x, y).score(tx, ty)


def test_virtual_metrology_beats_physics_alone():
    recipe, sensors, true, metrology = vm.run_furnace(200, seed=3)
    pred = vm.predict_online(recipe, sensors, metrology)
    assert vm.rmse(pred["physics + ML"], true) < 0.7 * vm.rmse(pred["physics only"], true)


def test_virtual_metrology_never_sees_the_future():
    recipe, sensors, _, metrology = vm.run_furnace(100, seed=0)
    changed = metrology.copy()
    changed[80:] += 1000.0
    a = vm.predict_online(recipe, sensors, metrology)
    b = vm.predict_online(recipe, sensors, changed)
    for name in vm.MODELS:
        np.testing.assert_array_equal(a[name][:81], b[name][:81])


def test_bayesian_optimization_is_fair_and_improves():
    x, y = ro.bayesian_optimization(15, seed=3)
    rx, ry = ro.random_search(15, seed=3)
    np.testing.assert_array_equal(x[:5], rx[:5])          # same starting trials
    assert ((x >= ro.LOW) & (x <= ro.HIGH)).all()
    assert y.min() < ry.min()
