"""工艺参数替换原子能力层。"""

from functools import partial

from .base import LineReplacement, ParameterBinding, ReplacerSpec
from .deform_parameters import (
    replace_keyword_last_value,
    replace_driving_roll_angular_speed,
    replace_movctl_constant_speed,
    replace_movctl_profile_peak_speed,
    replace_object_temperature,
    replace_ring_die_temperature,
    replace_ring_contact_parameters,
    replace_tc18_parameters,
    rescale_movctl_speed_profile,
)
from .registry import ReplacementRegistry


registry = ReplacementRegistry()
registry.register_fn(
    ("die_temperature", "top_die_speed", "shear_friction_factor", "contact_heat_transfer"),
    replace_tc18_parameters, kind="document", name="tc18_forging",
)
registry.register_fn(
    "roll_tmp", partial(replace_keyword_last_value, keyword="REFTMP"),
    kind="line",
)
registry.register_fn(
    "driving_roll_rad_speed", replace_driving_roll_angular_speed,
    kind="document",
)
registry.register_fn(
    "temp", partial(replace_keyword_last_value, keyword="NDTMP"),
    kind="line",
)
registry.register_fn(
    "speed", partial(replace_keyword_last_value, keyword="MOVCTL"),
    kind="line",
)
registry.register_fn(
    "pressure_roll_constant_speed",
    replace_movctl_constant_speed,
    kind="line",
)
registry.register_fn(
    "pressure_roll_profile_peak_speed",
    replace_movctl_profile_peak_speed,
    kind="document",
)
registry.register_fn(
    "workpiece_temperature", replace_object_temperature,
    kind="document",
)
registry.register_fn(
    "ring_die_temperature", replace_ring_die_temperature,
    kind="document",
)
registry.register_fn(
    ("ring_shear_friction_factor", "ring_contact_heat_transfer"),
    replace_ring_contact_parameters, kind="document", name="ring_contacts",
)
registry.register_fn(
    ("pressure_roll_speed_lower", "pressure_roll_speed_upper"),
    rescale_movctl_speed_profile,
    kind="document",
    name="pressure_roll_speed_profile",
)


__all__ = [
    "LineReplacement",
    "ParameterBinding",
    "ReplacementRegistry",
    "ReplacerSpec",
    "registry",
]
