"""Small contract anchors for evidence-gated regression migration (cost <.01s)."""
import numpy as np
import pytest

from validation.single_view_migrate import compare


def test_only_named_numeric_fields_can_migrate():
    old = {'radiance': np.array([[1., 2.]]), 'wl': np.array([450., 550.])}
    new = {'radiance': np.array([[1.1, 2.]]), 'wl': old['wl'].copy()}
    report = compare(old, new, {'radiance'})
    assert not report['radiance']['bitwise_equal']
    assert report['wl']['bitwise_equal']
    new['wl'][0] += 1.
    with pytest.raises(ValueError, match='unrelated regression field'):
        compare(old, new, {'radiance'})


def test_migration_rejects_population_change_before_writing():
    with pytest.raises(ValueError, match='population changed'):
        compare({'a': np.ones(1)}, {'a': np.ones(1), 'b': np.ones(1)}, {'a'})
