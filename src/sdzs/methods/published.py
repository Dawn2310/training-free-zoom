"""Published zero-shot results (%), the reference of the reproduction gate G1 (protocol section 6).

G1 compares the method's own image score (``native_image_auroc``) and the Pixel AUROC on
MVTec AD and VisA; the other values are shown for information. The AnomalyCLIP values were
compared on 2026-12-14 with a machine extract of the arXiv HTML (2310.18961); read the table
itself before quoting them in the paper.
"""

from __future__ import annotations

GATED = ("image_auroc", "pixel_auroc")
TOLERANCE = 2.0  # points

PUBLISHED: dict[str, dict] = {
    "visualad": {
        "source": "Hou et al., VisualAD, CVPR 2026, official CLIP results at commit ba7a866",
        "mvtec": {"image_auroc": 92.2, "pixel_auroc": 90.8},
        "visa": {"image_auroc": 84.7, "pixel_auroc": 95.8},
    },
    "anomalyclip": {
        "source": "Zhou et al., AnomalyCLIP, ICLR 2024, Tables 1-2",
        "mvtec": {"image_auroc": 91.5, "image_ap": 96.2, "pixel_auroc": 91.1, "aupro": 81.4},
        "visa": {"image_auroc": 82.1, "image_ap": 85.4, "pixel_auroc": 95.5, "aupro": 87.0},
        "btad": {"image_auroc": 88.3, "image_ap": 87.3, "pixel_auroc": 94.2, "aupro": 74.8},
        "mpdd": {"image_auroc": 77.0, "image_ap": 82.0, "pixel_auroc": 96.5, "aupro": 88.7},
    },
}

# Our summary column holding each published metric (the image metrics use the method's own score).
OUR_COLUMNS = {"image_auroc": "native_image_auroc", "image_ap": "native_image_ap", "pixel_auroc": "pixel_auroc",
               "aupro": "aupro"}

# Rows of the comparison table: zero-shot results (%) read on 2026-12-28 from the main tables of
# the arXiv HTML versions. Values come from the method's own paper unless "source" says otherwise;
# a metric that paper does not report is left out, never filled in from another paper.
LITERATURE: dict[str, dict] = {
    "WinCLIP": {
        "source": "Zhou et al. 2024, Table 1 (MVTec AD, VisA: marked there as original; MPDD: their rerun)",
        "mvtec": {"image_auroc": 91.8, "image_ap": 96.5, "pixel_auroc": 85.1, "aupro": 64.6},
        "visa": {"image_auroc": 78.1, "image_ap": 81.2, "pixel_auroc": 79.6, "aupro": 56.8},
        "mpdd": {"image_auroc": 63.6, "image_ap": 69.9, "pixel_auroc": 76.4, "aupro": 48.9},
    },
    "AnomalyCLIP": {
        "source": "Zhou et al. 2024 (arXiv 2310.18961), Table 1",
        **{name: PUBLISHED["anomalyclip"][name] for name in ("mvtec", "visa", "mpdd")},
    },
    "AdaCLIP": {
        "source": "Cao et al. 2024 (arXiv 2407.15795), Table 1; adds medical data to the auxiliary training set",
        "mvtec": {"image_auroc": 89.2, "pixel_auroc": 88.7},
        "visa": {"image_auroc": 85.8, "pixel_auroc": 95.5},
        "mpdd": {"image_auroc": 76.0, "pixel_auroc": 96.1},
    },
    "FiLo": {
        "source": "Gu et al. 2024 (arXiv 2404.13671), Table 1",
        "mvtec": {"image_auroc": 91.2, "pixel_auroc": 92.3},
        "visa": {"image_auroc": 83.9, "pixel_auroc": 95.9},
    },
    "AA-CLIP": {
        "source": "Ma et al. 2025 (arXiv 2503.06661), Tables 1-2, full training set",
        "mvtec": {"image_auroc": 90.5, "pixel_auroc": 91.9},
        "visa": {"image_auroc": 84.6, "pixel_auroc": 95.5},
        "mpdd": {"image_auroc": 75.1, "pixel_auroc": 96.7},
    },
    "Bayes-PFL": {
        "source": "Qu et al. 2025 (arXiv 2503.10080v3), Table 1",
        "mvtec": {"image_auroc": 92.3, "image_ap": 96.7, "pixel_auroc": 91.8, "aupro": 87.4, "pixel_ap": 48.3},
        "visa": {"image_auroc": 87.0, "image_ap": 89.2, "pixel_auroc": 95.6, "aupro": 88.9, "pixel_ap": 29.8},
    },
    "VisualAD": {
        "source": "Hou et al. 2026 (arXiv 2603.07952), Table 1, CLIP backbone",
        "mvtec": {"image_auroc": 92.2, "image_ap": 96.7, "pixel_auroc": 90.8, "aupro": 87.5, "pixel_ap": 41.2},
        "visa": {"image_auroc": 84.7, "image_ap": 87.6, "pixel_auroc": 95.8, "aupro": 91.0, "pixel_ap": 28.4},
    },
}
