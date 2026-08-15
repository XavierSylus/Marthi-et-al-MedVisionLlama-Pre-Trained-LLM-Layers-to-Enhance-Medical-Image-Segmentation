# Reproducing MedVisionLlama: Engineering Validation and Staged Experimental Analysis

> An independent, single-GPU reproduction of **MedVisionLlama: Leveraging Pre-Trained Large Language Model Layers to Enhance Medical Image Segmentation**.

This repository documents a rigorous attempt to reproduce and critically evaluate a recent medical image segmentation method that integrates frozen layers from a pre-trained large language model. Rather than treating a successful launch as the endpoint, I restored the full experiment pipeline, resolved blocking implementation failures, designed controlled comparisons, and reported both confirming and non-confirming results transparently.

## Research Contribution

This work demonstrates the ability to turn an incomplete or unstable research codebase into an inspectable experimental workflow:

- **Research-code recovery:** restored the training, validation, testing, metric, logging, and visualization pipeline.
- **Root-cause-oriented debugging:** traced CUDA indexing failures, metric-memory failures, incomplete result logging, and headless plotting stalls to their underlying implementation points.
- **Controlled empirical evaluation:** compared `ViT_Baseline` and `MedVisionLlama` under matched single-GPU conditions and data fractions.
- **Scientific judgment:** distinguishes engineering reproducibility from performance reproducibility and reports deviations from the paper's central performance claim without overstating the evidence.

The result is a reproducible, evidence-based record of what holds, what does not yet hold, and what should be investigated next.

---

## 1. Original Paper

**Title:** *MedVisionLlama: Leveraging Pre-Trained Large Language Model Layers to Enhance Medical Image Segmentation*

**Central idea:** The method introduces frozen layers from a pre-trained large language model into a medical image segmentation architecture, with the goal of improving feature refinement—particularly in limited-data settings.

---

## 2. Reproduction Scope

All experiments were conducted on **one RTX PRO 6000 GPU**. Given this compute constraint, I adopted a staged experimental design rather than claiming a direct, full-scale replication of the original training regime.

The completed scope includes:

- end-to-end runs of `ViT_Baseline` and `MedVisionLlama`
- successful loading of Llama checkpoints
- training, validation, and testing on `Task01_BrainTumour`
- experiments with 10% and 30% data fractions, plus a reported full-evaluation setting
- persistent storage of learning curves, CSV logs, and test metrics
- implementation-level fixes required for stable single-GPU execution

---

## 3. Environment

### Hardware

- GPU: **RTX PRO 6000 ×1**
- Batch size: `1`

### Software

- Python
- PyTorch
- MONAI and related medical-imaging dependencies
- Custom environment: `medvision_env`

---

## 4. Dataset and Shared Configuration

**Dataset:** `Task01_BrainTumour`

| Setting | Value |
| --- | --- |
| Dataset manifest | `./Task01_BrainTumour/dataset.json` |
| Image size | `128,128,128` |
| Patch size | `8,8,8` |
| Batch size | `1` |

---

## 5. Engineering Contributions

Stable experimentation required several targeted corrections to the original implementation. Each change addressed an observed failure mode rather than introducing a workaround.

### 5.1 OutputProjection reconstruction

The original `OutputProjection` relied on `unfoldNd.FoldNd` and triggered CUDA scatter/gather index errors during execution. I reconstructed the projection path using:

1. a `Linear` projection;
2. reshaping to the patch grid;
3. tensor permutation; and
4. reshaping back to `[B, C, H, W, D]`.

This removed the faulty indexing path and enabled stable forward and backward passes.

### 5.2 Memory-safe NSD evaluation

The original `nsd_score` implementation could exhaust memory when foreground voxel counts were high. I replaced it with a surface-voxel-based CPU implementation using chunked `cdist` calculations. I also standardized the return behavior of `dice_score` and `nsd_score`, resolving downstream `.item()` type errors.

### 5.3 Complete and consistent experiment logging

I extended CSV logging to retain:

- `Test Loss`
- `Test Dice`
- `Test NSD`

This keeps console logs, CSV records, and plotted curves aligned, making experiments easier to inspect and compare.

### 5.4 Headless visualization reliability

I replaced `plt.show()` with `plt.close()` so training does not stall after completion in non-interactive environments.

---

## 6. Experimental Protocol

### Common command

```bash
python main.py \
  --data_dir ./Task01_BrainTumour \
  --data_file ./Task01_BrainTumour/dataset.json \
  --epochs 10 \
  --lr 2e-3 \
  --batch_size 1 \
  --image_size 128,128,128 \
  --patch_size 8,8,8
```

### Comparison axes

| Dimension | Settings |
| --- | --- |
| Model variants | `ViT_Baseline`, `MedVisionLlama` |
| Data fraction | `ten`, `thirty` |
| Evaluation settings | `e10`, `30pct`, `full_eval` |
| Metrics | loss, Dice, normalized surface distance (NSD) |

---

## 7. Main Results

### A. 10% data, `e10`

| Model | Train Loss | Val Loss | Train Dice | Val Dice | Train NSD | Val NSD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT_Baseline | 0.1719 | 0.1593 | 0.6754 | 0.6976 | 0.5265 | 0.5262 |
| MedVisionLlama | 0.1481 | 0.1634 | 0.7210 | 0.6902 | 0.5637 | 0.5536 |

### B. 30% data

| Model | Train Loss | Val Loss | Test Loss | Train Dice | Val Dice | Test Dice | Train NSD | Val NSD | Test NSD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT_Baseline | 0.1510 | 0.1791 | 0.1839 | 0.7171 | 0.6642 | 0.6509 | 0.5484 | 0.5177 | 0.5012 |
| MedVisionLlama | 0.2602 | 0.4799 | 0.4785 | 0.5097 | 0.0858 | 0.0852 | 0.4111 | 0.1908 | 0.1703 |

### C. Reported full-evaluation run

| Model | Train Loss | Val Loss | Test Loss | Train Dice | Val Dice | Test Dice | Train NSD | Val NSD | Test NSD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT_Baseline | 0.1510 | 0.1791 | 0.1839 | 0.7171 | 0.6642 | 0.6509 | 0.5484 | 0.5177 | 0.5012 |
| MedVisionLlama | 0.2602 | 0.4799 | 0.4785 | 0.5097 | 0.0858 | 0.0852 | 0.4111 | 0.1908 | 0.1703 |

---

## 8. Evidence-Based Interpretation

### What was successfully reproduced

The engineering pipeline is functional: both architectures can be trained; Llama checkpoints load correctly; and the training, validation, testing, metric, CSV, and visualization paths operate end to end. Across runs, loss decreases and Dice/NSD improve in meaningful settings, showing that the pipeline supports genuine learning rather than empty execution.

### What the experiments show

- **10% data, `e10`:** the two methods are broadly comparable. `ViT_Baseline` achieves a slightly higher validation Dice score (0.6976 vs. 0.6902), whereas `MedVisionLlama` achieves a slightly higher validation NSD (0.5536 vs. 0.5262).
- **30% data:** `ViT_Baseline` is materially more stable. The reported `MedVisionLlama` run degrades sharply on validation and test Dice/NSD.
- **Reported full-evaluation run:** the same pattern remains: the baseline is stable while `MedVisionLlama` shows substantial degradation under the current configuration.

### Scientific conclusion

> This repository establishes an **engineering reproduction** and a **verifiable staged experimental reproduction** on `Task01_BrainTumour`. Under the present single-GPU configuration, it does **not** yet establish the paper's central claim that `MedVisionLlama` consistently outperforms `ViT_Baseline`.

This distinction is intentional. A credible reproduction should preserve negative or mixed findings, identify the boundary of the current evidence, and turn the remaining mismatch into a concrete research question rather than an unsupported conclusion.

---

## 9. Representative Curves

### ViT_Baseline (10% data, `e10`)

![ViT Dice](assets/Task01_BrainTumour_ViT_Baseline_e10/Task01_BrainTumour_ViT_Baseline_e10_dice_curve.png)
![ViT Loss](assets/Task01_BrainTumour_ViT_Baseline_e10/Task01_BrainTumour_ViT_Baseline_e10_loss_curve.png)
![ViT NSD](assets/Task01_BrainTumour_ViT_Baseline_e10/Task01_BrainTumour_ViT_Baseline_e10_nsd_curve.png)

### MedVisionLlama (10% data, `e10`)

![MedVisionLlama Dice](assets/Task01_BrainTumour_MedVisionLlama_e10/Task01_BrainTumour_MedVisionLlama_e10_dice_curve.png)
![MedVisionLlama Loss](assets/Task01_BrainTumour_MedVisionLlama_e10/Task01_BrainTumour_MedVisionLlama_e10_loss_curve.png)
![MedVisionLlama NSD](assets/Task01_BrainTumour_MedVisionLlama_e10/Task01_BrainTumour_MedVisionLlama_e10_nsd_curve.png)

### ViT_Baseline (30% data)

![ViT 30pct Dice](assets/Task01_BrainTumour_ViT_Baseline_30pct/Task01_BrainTumour_ViT_Baseline_30pct_dice_curve.png)
![ViT 30pct Loss](assets/Task01_BrainTumour_ViT_Baseline_30pct/Task01_BrainTumour_ViT_Baseline_30pct_loss_curve.png)
![ViT 30pct NSD](assets/Task01_BrainTumour_ViT_Baseline_30pct/Task01_BrainTumour_ViT_Baseline_30pct_nsd_curve.png)

### MedVisionLlama (30% data)

![MedVisionLlama 30pct Dice](assets/Task01_BrainTumour_MedVisionLlama_30pct/Task01_BrainTumour_MedVisionLlama_30pct_dice_curve.png)
![MedVisionLlama 30pct Loss](assets/Task01_BrainTumour_MedVisionLlama_30pct/Task01_BrainTumour_MedVisionLlama_30pct_loss_curve.png)
![MedVisionLlama 30pct NSD](assets/Task01_BrainTumour_MedVisionLlama_30pct/Task01_BrainTumour_MedVisionLlama_30pct_nsd_curve.png)

---

## 10. Completed Experiments

- `Task01_BrainTumour_ViT_Baseline`
- `Task01_BrainTumour_ViT_Baseline_e10`
- `Task01_BrainTumour_ViT_Baseline_30pct`
- `Task01_BrainTumour_ViT_Baseline_full_eval`
- `Task01_BrainTumour_MedVisionLlama_e10`
- `Task01_BrainTumour_MedVisionLlama_30pct`
- `Task01_BrainTumour_MedVisionLlama_full_eval`

---

## 11. Limitations and Next Questions

The current evidence has clear boundaries:

- evaluation is concentrated on `Task01_BrainTumour`
- experiments use one RTX PRO 6000 GPU with batch size 1
- additional MSD datasets have not yet been evaluated
- repeated trials across multiple random seeds remain to be completed
- the present configuration does not support a strict paper-level performance-reproduction claim

The next research steps are therefore well defined:

1. extend the protocol to additional MSD datasets;
2. standardize the full evaluation procedure;
3. repeat key settings across random seeds; and
4. isolate the source of `MedVisionLlama` instability under the present training configuration before moving closer to the original paper's setup.

---

## 12. Repository Positioning

> **Paper reproduction · research-code engineering · controlled experimental analysis**

This repository preserves more than final numbers. It records the debugging decisions, evaluation safeguards, experimental comparisons, and evidence-based interpretation necessary to make a reproduction credible and useful for subsequent research.
