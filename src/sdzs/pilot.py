"""Categories of the zoom pilot, chosen from the masks alone (protocol section 13)."""

from __future__ import annotations

import pandas as pd

ROLES = ("small_heavy", "large_heavy", "balanced")


def category_mix(regions: pd.DataFrame, images: pd.DataFrame, small_below: float) -> pd.DataFrame:
    """Per category: normal and defective images, and the share whose largest region is small (XS or S).

    ``regions`` has one row per defect region (``image_id``, ``area_frac``); ``images`` one
    row per usable image (``category``, ``image_id``, ``image_label``).
    """
    largest = regions.groupby("image_id")["area_frac"].max()
    defective = images[images["image_label"] == 1]
    small = defective["image_id"].map(largest) < small_below
    mix = pd.DataFrame({"normal": images[images["image_label"] == 0].groupby("category").size(),
                        "defect": defective.groupby("category").size(),
                        "small_share": small.groupby(defective["category"]).mean()})
    return mix.fillna({"normal": 0, "defect": 0}).rename_axis("category").reset_index()


def choose_categories(mix: pd.DataFrame, min_defect: int = 20, min_normal: int = 10) -> dict[str, str]:
    """One category per role; ties go to more defective images, then to the alphabetical order."""
    eligible = mix[(mix["defect"] >= min_defect) & (mix["normal"] >= min_normal)]
    distance = {"small_heavy": 1 - eligible["small_share"], "large_heavy": eligible["small_share"],
                "balanced": (eligible["small_share"] - 0.5).abs()}
    chosen: dict[str, str] = {}
    for role in ROLES:
        ranked = eligible.assign(distance=distance[role].round(9))
        ranked = ranked[~ranked["category"].isin(chosen.values())]
        ranked = ranked.sort_values(["distance", "defect", "category"], ascending=[True, False, True])
        if len(ranked):
            chosen[role] = str(ranked["category"].iloc[0])
    return chosen
