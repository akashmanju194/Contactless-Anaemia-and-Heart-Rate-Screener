"""WHO haemoglobin thresholds for anemia (g/dL), at sea level.

WHO, "Haemoglobin concentrations for the diagnosis of anaemia and
assessment of severity" (2011):
    children 6-59 months     < 11.0
    children 5-11 years      < 11.5
    children 12-14 years     < 12.0
    non-pregnant women 15+   < 12.0
    men 15+                  < 13.0
(Pregnant women < 11.0; pregnancy is not recorded in our datasets, so
women are treated as non-pregnant.)
"""

from __future__ import annotations

import math


def who_threshold(age_years: float, sex: str | None) -> float:
    if age_years is None or math.isnan(age_years):
        raise ValueError("age needed for the WHO threshold")
    if age_years < 5:
        return 11.0
    if age_years < 12:
        return 11.5
    if age_years < 15:
        return 12.0
    s = (sex or "").strip().upper()[:1]
    if s == "M":
        return 13.0
    if s == "F":
        return 12.0
    raise ValueError(f"sex needed for the WHO adult threshold, got {sex!r}")


def is_anemic(hb: float, age_years: float, sex: str | None) -> bool:
    return hb < who_threshold(age_years, sex)
