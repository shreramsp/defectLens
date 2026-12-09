"""Published MVTec AD results used for the sanity check in notebook 03.

Values are copied exactly from the cited sources (fractions, 0–1). Published numbers use
the *full* MVTec test folder, so we compare them with our full-folder AUROC (validation +
held-out test halves together), not with our held-out-only headline numbers.
"""

REFERENCES = {
    # anomalib model READMEs (anomalib's own benchmark, seed 42).
    "anomalib PatchCore (WRN-50)": {
        "source": "https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/patchcore/README.md",
        "image_auroc": {"bottle": 1.000, "carpet": 0.984, "grid": 0.959, "screw": 0.960},
        "pixel_auroc": {"bottle": 0.984, "carpet": 0.988, "grid": 0.968, "screw": 0.989},
    },
    "anomalib PatchCore (ResNet-18)": {
        "source": "https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/patchcore/README.md",
        "image_auroc": {"bottle": 1.000, "carpet": 0.970, "grid": 0.947, "screw": 0.943},
        "pixel_auroc": {"bottle": 0.981, "carpet": 0.986, "grid": 0.955, "screw": 0.991},
    },
    "anomalib EfficientAD-S": {
        "source": "https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/efficient_ad/README.md",
        "image_auroc": {"bottle": 1.000, "carpet": 0.982, "grid": 1.000, "screw": 0.960},
    },
    "anomalib EfficientAD-M": {
        "source": "https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/models/image/efficient_ad/README.md",
        "image_auroc": {"bottle": 0.991, "carpet": 0.972, "grid": 0.998, "screw": 0.975},
    },
    # PatchCore paper (Roth et al., CVPR 2022, arXiv 2106.08265), Tables S1 and S2.
    "PatchCore paper (10% coreset)": {
        "source": "https://arxiv.org/abs/2106.08265 (Tables S1, S2)",
        "image_auroc": {"bottle": 1.000, "carpet": 0.987, "grid": 0.979, "screw": 0.970},
        "pixel_auroc": {"bottle": 0.986, "carpet": 0.991, "grid": 0.987, "screw": 0.994},
    },
    "PatchCore paper (1% coreset)": {
        "source": "https://arxiv.org/abs/2106.08265 (Tables S1, S2)",
        "image_auroc": {"bottle": 1.000, "carpet": 0.980, "grid": 0.986, "screw": 0.964},
        "pixel_auroc": {"bottle": 0.985, "carpet": 0.989, "grid": 0.986, "screw": 0.992},
    },
}

# EfficientAD paper (Batzner et al., WACV 2024, arXiv 2303.14535): only MVTec AD means over
# all 15 categories are published (Tables 10, 12), so they are quoted for context only.
EFFICIENTAD_PAPER_MEANS = {
    "source": "https://arxiv.org/abs/2303.14535 (Tables 10 and 12)",
    "EfficientAD-S": {"image_auroc": 0.988, "aupro_30": 0.931},
    "EfficientAD-M": {"image_auroc": 0.991, "aupro_30": 0.935},
    "PatchCore (their reproduction)": {"image_auroc": 0.987, "aupro_30": 0.927},
}
