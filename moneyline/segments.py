"""Weight-class grouping for betting-segment selection.

Distinguishes women's classes from men's, unlike
``moneyline.features.age.division_group`` which lumps women's classes
into the ``light`` bucket for purposes of fitting age-decline curves.

The 5-seed segment analysis (2026-05-06) showed the model has
fundamentally different reliability across these four buckets:

    light  (men's): 5/5 seeds positive ROI, mean +21.6%
    mid    (men's): 5/5 seeds positive ROI, mean +26.5%
    heavy  (men's): 5/5 seeds NEGATIVE ROI, mean −12.1%
    womens (any):   3/5 seeds negative ROI, mean −6.8%

Production betting excludes ``heavy`` and ``womens`` per
``config.MONEYLINE_EXCLUDED_WEIGHT_GROUPS``. The features themselves
are still computed across all groups (training data spans every
class), but bets are only placed in the buckets where the model has
a robust positive signal.
"""

from __future__ import annotations


# Men's classes only — women's are handled by the prefix check below.
LIGHT_MENS = {"Flyweight", "Bantamweight", "Featherweight"}
MID_MENS = {"Lightweight", "Welterweight"}
HEAVY_MENS = {"Middleweight", "Light Heavyweight", "Heavyweight"}


def weight_class_group(weight_class: str | None) -> str:
    """Return one of ``light``, ``mid``, ``heavy``, ``womens``, ``unknown``.

    Women's classes always return ``womens`` regardless of weight, since
    the segment analysis showed the model's signal strength on women's
    fights is fundamentally different from men's (no per-division curve
    fit, smaller training sample, different age dynamics).
    """
    if not weight_class:
        return "unknown"
    s = weight_class.strip()
    if s.lower().startswith("women"):
        return "womens"
    if s in LIGHT_MENS:
        return "light"
    if s in MID_MENS:
        return "mid"
    if s in HEAVY_MENS:
        return "heavy"
    return "unknown"


def is_excluded(weight_class: str | None, excluded_groups: tuple[str, ...]) -> bool:
    """True if the fight's weight-class group is in the exclusion list."""
    return weight_class_group(weight_class) in excluded_groups
