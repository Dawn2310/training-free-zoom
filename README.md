<div align="center">

# Training-Free Zooming for Small Defect Localization in Zero-Shot Industrial Inspection

**Nguyen Luong Hai Dang** · FPT University, Ho Chi Minh City, Vietnam

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2E7D32)](LICENSE)

[Method](#method) · [Results](#results) · [Quick start](#quick-start) · [Reproduce the paper](#reproduce-the-paper) · [Citation](#citation)

</div>

In the full image, a small defect covers only a few patches of a zero-shot anomaly detector's feature grid. **Top-4** spends four extra views on selected regions: it reads the frozen detector's own full-image anomaly map, selects four windows, re-encodes them with the same detector and fuses the results. It needs no training, no labels and no second model.

![Overview of Top-4 zooming](assets/method.png)

## Highlights

- **Better localization of small defects.** Top-4 raises small-defect sIoU by 4.28 to 10.62 points over the full view, for two detectors on three datasets.
- **Location matters, not only the number of views.** Top-4 beats random and grid selection of the same number of windows in all six detector–dataset pairs. Four fixed central windows are a much stronger control: they match or beat Top-4 on the original images and [lose to it on off-center ones](#where-to-place-the-four-windows).
- **Most of the gain does not need extra image detail.** Crops shrunk to about the sampling density of the full view keep 84–98% of it. Lighter smoothing of the crops explains less than half.
- **The limits are measured too.** Large defects do not benefit, and the effect on standard aggregate metrics is mixed. See [Limits](#limits).

## Method

1. Run the frozen detector on the full image to obtain a logit map $z_0$.
2. Score 16 overlapping windows (4 × 4 lattice, 30% overlap) by the mean of their top 10% logits.
3. Keep four windows greedily, with a pairwise IoU of at most 0.15.
4. Run the same detector on each crop, resized to its input size.
5. Fuse the crop maps $z_v$ with $z_0$, using floored Hann weights $a_v$ and $\lambda = 4$:

$$z = \frac{z_0 + \lambda \sum_v a_v z_v}{1 + \lambda \sum_v a_v}$$

Localization is scored with the segment-adjusted IoU, $\mathrm{sIoU} = C / (1 + \mathrm{OSR})$. It combines the coverage $C$ of a defect with the excess background $\mathrm{OSR}$ of the predictions that touch it. A missed defect scores zero.

## Results

Small-defect sIoU in points (defects below 0.5% of the image area, 1% pixel false-positive rate, mean over product categories). Brackets give paired 95% bootstrap intervals.

| Detector | Dataset | Full image | **Top-4** | Gain over full image | Gain over random-4 | Gain over grid-4 |
|---|---|---:|---:|---:|---:|---:|
| AnomalyCLIP | MVTec AD | 15.03 | **22.56** | +7.53 [5.85, 9.23] | +3.41 [1.72, 4.94] | +4.66 [2.83, 6.46] |
| AnomalyCLIP | VisA | 7.49 | **11.77** | +4.28 [3.75, 4.94] | +2.19 [1.59, 2.86] | +2.29 [1.67, 2.93] |
| AnomalyCLIP | MPDD (held out) | 14.09 | **21.19** | +7.10 [5.22, 9.10] | +3.72 [2.28, 5.27] | +4.98 [3.35, 6.73] |
| VisualAD | MVTec AD | 18.85 | **24.55** | +5.69 [4.43, 7.40] | +2.78 [1.78, 4.00] | +3.83 [2.65, 5.32] |
| VisualAD | VisA | 9.62 | **14.06** | +4.44 [3.94, 4.99] | +2.47 [2.00, 3.01] | +2.48 [1.92, 3.06] |
| VisualAD | MPDD (held out) | 15.71 | **26.32** | +10.62 [6.44, 13.75] | +5.11 [3.24, 6.97] | +6.35 [2.46, 9.17] |

MVTec AD and VisA exclude the six pilot categories used to make design decisions.

<div align="center">
<img src="assets/siou_by_size.png" width="760" alt="sIoU by defect size for each detector, dataset and window policy">
<br>
<em>sIoU by defect size: XS &lt; 0.1% ≤ S &lt; 0.5% ≤ M &lt; 2% ≤ L of the image area.</em>
</div>

### Where to place the four windows

Two exploratory policies use the same overlapping 2 × 2 block of windows. Center-4 keeps it in the middle of every image. Block-4 moves it to where the anomaly map is highest.

| Detector | Dataset | Center-4 | Block-4 | Top-4 | Block-4 − Center-4 | Block-4 − Top-4 |
|---|---|---:|---:|---:|---:|---:|
| AnomalyCLIP | MVTec AD | 21.00 | 24.90 | 22.56 | +3.89 [2.12, 5.47] | +2.33 [0.68, 3.92] |
| AnomalyCLIP | VisA | 13.10 | 13.09 | 11.77 | −0.02 [−0.50, 0.48] | +1.31 [0.80, 1.84] |
| AnomalyCLIP | MPDD | 21.44 | 22.79 | 21.19 | +1.35 [0.32, 2.45] | +1.60 [0.49, 2.62] |
| VisualAD | MVTec AD | 23.60 | 27.16 | 24.55 | +3.57 [2.28, 5.20] | +2.61 [1.29, 4.11] |
| VisualAD | VisA | 14.17 | 15.09 | 14.06 | +0.92 [0.59, 1.27] | +1.03 [0.54, 1.51] |
| VisualAD | MPDD | 27.00 | 26.32 | 26.32 | −0.68 [−1.95, 0.52] | −0.00 [−1.79, 1.54] |

On images cut so that the product is off-center, Top-4 beat Center-4 in all four pairs tested (by 2.25 to 2.97 points), and Block-4 did too (by 3.01 to 6.36). Block-4 lowered large-defect sIoU on MPDD by about 2 points more than Top-4. These comparisons were designed after the main results and are not corrected for multiple comparisons.

### Limits

- **Cost.** Top-4 runs the detector five times per image and takes 4.3 to 5.3 times the full-view latency on a T4.
- **Large defects.** Large-defect sIoU fell on MPDD with AnomalyCLIP (6.17 points) and on all three datasets with VisualAD (2.73 to 4.96 points). On MPDD, only one category was eligible. A gate that cancels the zoom when the full view already predicts a large region removed most of this loss, except for VisualAD on MVTec AD, where about half remained.
- **Larger full view.** Against a full view enlarged to a comparable latency (AnomalyCLIP only), the advantage was statistically supported only on VisA. At a 5% false-positive rate, the larger full view was better on MVTec AD and VisA.
- **Aggregate metrics.** AUPRO rose in five of six pairs, pixel AP in four and pixel AUROC in one. The method does not claim state-of-the-art aggregate scores.
- **Development data.** The zoom parameters came from an exploratory study on VisA categories. A crop weight of 8 instead of 4 localizes small defects better and large ones worse. MPDD is the only held-out dataset.

## Quick start

```bash
git clone https://github.com/Dawn2310/training-free-zoom.git
cd training-free-zoom
pip install -e ".[dev]"
pytest -q          # CPU tests, no dataset needed
```

### Use Top-4 with your own detector

Wrap the detector in an `Adapter` that returns one anomaly map per input image. The zoom handles the windows, the crops and the fusion.

```python
import torch
from sdzs.config import ZoomConfig
from sdzs.methods import Adapter, Prediction
from sdzs.zoom import zoom_predict


class MyDetector(Adapter):
    name = "my_detector"
    score_space = "prob"  # maps in [0, 1]; use "logit" for real-valued maps

    def predict(self, images, regions, sizes=None):
        # images: list of uint8 tensors (3, h, w), either the full image or crops.
        # Resize to your input size, run the model, and resize each map back to its (h, w).
        sizes = sizes or [tuple(image.shape[-2:]) for image in images]
        maps = [my_model_map(image, size) for image, size in zip(images, sizes)]
        return Prediction(maps, torch.stack([m.max() for m in maps]))


detector = MyDetector()
detector.setup(torch.device("cuda"))
anomaly_logits = zoom_predict(detector, image, ZoomConfig(), k=4)  # image: uint8 (3, H, W) on the GPU
```

`my_model_map` stands for your model. The two adapters used in the paper are in [`src/sdzs/methods`](src/sdzs/methods).

## Reproduce the paper

The experiments ran on Google Colab with a T4 GPU, with data and results kept on Google Drive.

**1. Prepare Drive.** Copy this repository to `MyDrive/sdzs/code` and the original dataset archives to `MyDrive/sdzs/archives`:

```
MyDrive/sdzs/
├── code/        this repository
├── archives/
│   ├── mvtec/   mvtec_anomaly_detection.tar.xz
│   ├── visa/    VisA_20220922.tar
│   └── mpdd/    MPDD.zip
├── prepared/    written by notebook 00
└── runs/        results of every run
```

| Dataset | Source |
|---|---|
| MVTec AD | [mvtec.com](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) |
| VisA | [AWS Registry of Open Data](https://registry.opendata.aws/visa/) |
| MPDD | [github.com/stepanje/MPDD](https://github.com/stepanje/MPDD) |

**2. Run the notebooks in order.** Each one saves its progress and resumes after a disconnect.

| Notebook | Runtime | Purpose |
|---|---|---|
| [`00_prepare_data`](notebooks/00_prepare_data.ipynb) | CPU | Tests, dataset checks, defect sizes |
| [`01_evaluate`](notebooks/01_evaluate.ipynb) | T4 | Reproduce the published full-view results of AnomalyCLIP |
| [`02_size_diagnosis`](notebooks/02_size_diagnosis.ipynb), [`03_metric_analysis`](notebooks/03_metric_analysis.ipynb) | CPU | Detection rate by defect size, checks of the metric |
| [`04_localization`](notebooks/04_localization.ipynb) | T4 | Pilot, then zoom policies on MVTec AD and VisA |
| [`05_fusion_analysis`](notebooks/05_fusion_analysis.ipynb) | CPU | Fusion variants, chosen on the pilot categories |
| [`06_final_round`](notebooks/06_final_round.ipynb) | T4 | Shrunken crops, matched-latency full view, MPDD |
| [`07_visualad`](notebooks/07_visualad.ipynb) | T4 | Replication with VisualAD |
| [`08_paper_figures`](notebooks/08_paper_figures.ipynb) | CPU | Per-category gains and figures |
| [`09_standard_table`](notebooks/09_standard_table.ipynb) | T4 | Standard metrics next to published results |
| [`10_robustness`](notebooks/10_robustness.ipynb) | T4 | Smoothing, false-positive rate, fusion weight and window-choice checks |
| [`11_extensions`](notebooks/11_extensions.ipynb) | T4 | Defect positions, block placement, gated zoom, off-center images |

The text in most notebooks is in Vietnamese. The official code and checkpoints of [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) and [VisualAD](https://github.com/7HHHHH/VisualAD) are downloaded at a pinned commit when a run starts; they are not part of this repository.

<details>
<summary><b>Names used in the code and in the paper</b></summary>

<br>

Comments that cite a "protocol section" refer to the internal study protocol.

| Code | Paper |
|---|---|
| `full@0`, `topk@4`, `random@4`, `grid@4`, `all@16` | Full image, Top-4, random-4, grid-4, All-16 |
| `topk_low@4`, `random_low@4` | Top-4-low, random-4-low |
| `quad@4`, `detail@4`, `explore@4`, `fullhr@0` | Quad-4, 3+detail, 3+random, Full-HR |
| H5, H7, H9 | H1, H2, H3 |
| H11, H12, H13, H14 | D > 0, I > 0, 3+detail against Top-4 and 3+random, Top-4 against Full-HR |
| `center`, `topk_wide`, `full_fine` (`robustness.py`) | Center-4, Top-4-wide, full image with the smoothing of a crop |

</details>

## Repository structure

```
src/sdzs/
├── zoom.py            window scores, selection policies, fusion
├── localization.py    sIoU, coverage and excess background per defect
├── metrics.py         image and pixel AUROC, AP, AUPRO
├── sizes.py           defect size groups
├── methods/           detector interface, AnomalyCLIP and VisualAD adapters
├── data/              dataset manifests, checks and preparation
├── evaluate.py        evaluation of one detector under every zoom configuration
├── hypotheses.py      bootstrap intervals and Holm-corrected tests
├── final_round.py     controls and the MPDD validation
├── visualad_round.py  replication with VisualAD
├── standard_table.py  comparison with published results
├── robustness.py      checks of smoothing, thresholds, fusion weight and window choice
├── placement.py       defect positions, fixed and map-based blocks of windows
├── gating.py          zoom only where the full view asks for it
└── offcenter.py       the policies on images cut off-center
notebooks/             Colab notebooks
tests/                 CPU tests
```

## Citation

The paper is not published yet. Until then, please cite the manuscript:

```bibtex
@unpublished{nguyen2026trainingfree,
  title  = {Training-Free Zooming for Small Defect Localization in Zero-Shot Industrial Inspection},
  author = {Nguyen, Luong Hai Dang},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/Dawn2310/training-free-zoom}
}
```

## License and acknowledgements

The code is released under the [MIT License](LICENSE). The datasets, detectors and checkpoints keep their own terms. The product image in the method figure comes from [MPDD](https://doi.org/10.1109/ICUMT54235.2021.9631567) (Jezek et al., 2021). We thank the authors of AnomalyCLIP, VisualAD, MVTec AD, VisA and MPDD for sharing their work.
