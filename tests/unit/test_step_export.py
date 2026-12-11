import cadquery as cq
import pytest

from gongtu_v2.viewer.step_export import Kernel


@pytest.fixture
def curved_solid():
    frustum = cq.Solid.makeCone(20, 9, 40)
    notch = cq.Workplane("XY").box(30, 16, 15).translate((-20, 0, 27)).val()
    return frustum.cut(notch)


def test_curved_solid_accepts_bounded_adaptive_fallback(monkeypatch, curved_solid):
    kernel = Kernel("ocp")
    strict_integrate = kernel.props.VolumeProperties_s
    fallback_integrate = kernel.props.VolumePropertiesGK_s

    def strict_with_high_error(*args):
        strict_integrate(*args)
        return 6e-7

    def fallback_with_usable_error(*args):
        fallback_integrate(*args)
        return 5e-9

    monkeypatch.setattr(kernel.props, "VolumeProperties_s", strict_with_high_error)
    monkeypatch.setattr(kernel.props, "VolumePropertiesGK_s", fallback_with_usable_error)

    metrics = kernel.metrics(curved_solid)

    assert metrics["volume_mm3"] == pytest.approx(26091.064, rel=1e-6)
    assert metrics["volume_integration_epsilon"] == pytest.approx(1e-8)
    assert metrics["max_volume_integration_error_estimate"] == 5e-9


@pytest.mark.parametrize("fallback_error", [3e-7, -1, float("nan")])
def test_rejects_divergent_volume_integration(monkeypatch, curved_solid, fallback_error):
    kernel = Kernel("ocp")
    strict_integrate = kernel.props.VolumeProperties_s
    fallback_integrate = kernel.props.VolumePropertiesGK_s

    def strict_with_high_error(*args):
        strict_integrate(*args)
        return 6e-7

    def divergent_fallback(*args):
        fallback_integrate(*args)
        return fallback_error

    monkeypatch.setattr(kernel.props, "VolumeProperties_s", strict_with_high_error)
    monkeypatch.setattr(kernel.props, "VolumePropertiesGK_s", divergent_fallback)

    with pytest.raises(RuntimeError, match=f"error estimate={fallback_error:g}"):
        kernel.metrics(curved_solid)


@pytest.mark.parametrize("mass", [0, -1, float("nan"), float("inf")])
def test_rejects_nonpositive_or_nonfinite_volume(monkeypatch, curved_solid, mass):
    kernel = Kernel("ocp")

    class InvalidVolumeProperties:
        def Mass(self):
            return mass

    monkeypatch.setattr(kernel.GProp, "GProp_GProps", InvalidVolumeProperties)
    monkeypatch.setattr(kernel.props, "VolumeProperties_s", lambda *args: 0.0)

    with pytest.raises(ValueError, match="positive finite oriented volume"):
        kernel.metrics(curved_solid)
