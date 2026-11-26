"""Analytic checks of the frozen 1995 equation; no chemical accuracy claims."""
import importlib.util
import math
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('lucey_diagnostic',Path(__file__).parents[1]/'scripts/apollo/test_lucey1995.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_horizontal_ray_preserves_negative_prediction():
    theta,fe,feo=module.predict(.21,.21*1.26)
    assert theta==pytest.approx(0)
    assert fe==pytest.approx(-6.82)
    assert feo<0  # No clipping to make the answer look physical.

def test_45_degree_ray_uses_radians_and_elemental_iron():
    theta,fe,feo=module.predict(.21,.21*1.06)
    assert theta==pytest.approx(math.pi/4)
    assert fe==pytest.approx(7.183649252376502)
    assert feo*(55.845/(55.845+15.999))==pytest.approx(fe)

@pytest.mark.parametrize('r750,r950',[(.01,.1),(0,.1),(float('nan'),.1),(.2,-.1)])
def test_reject_undefined_or_unsupported_inputs(r750,r950):
    with pytest.raises(ValueError): module.predict(r750,r950)
