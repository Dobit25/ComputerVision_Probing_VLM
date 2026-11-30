# Probing CLIP ViT-B/32: Zero-Shot Classification and Its Failure Modes

Computer Vision course project, Topic 14, Group 5.

We keep one frozen CLIP ViT-B/32 checkpoint and ask where zero-shot recognition stops being reliable. Each test comes with a control, so that a failure can be traced to the skill under test (counting, left and right, negation, fine-grained names, prompt wording, Vietnamese prompts) and not to the model failing to recognise the objects in the first place.

The final report is [reports/final_report.pdf](reports/final_report.pdf).

## Main results

Zero-shot classification on the official test splits, prompt "a photo of a {class}.":

| Dataset | Classes | Test images | Top-1 (%) | 7-template ensemble (%) | Ensemble minus baseline, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | --- |
| CIFAR-100 | 100 | 10,000 | 64.48 | 64.97 | +0.49 [0.10, 0.89] |
| Flowers102 | 102 | 6,149 | 63.77 | 65.46 | +1.69 [1.19, 2.20] |
| Oxford-IIIT Pet | 37 | 3,669 | 85.06 | 85.61 | +0.55 [0.05, 1.04] |
| DTD (partition 1) | 47 | 1,880 | 42.45 | 41.91 | -0.53 [-1.49, 0.32] |
| Food-101 | 101 | 25,250 | 82.31 | 83.52 | +1.21 [1.02, 1.40] |

Synthetic probes. The control asks for the color or shape of the same objects, so a low score with a high control points to the skill being tested rather than to recognition:

| Probe | Trials | Accuracy (%) | Control (%) |
| --- | ---: | ---: | ---: |
| Counting | 1,080 | 32.87 | 74.44 |
| Spatial relation | 720 | 29.58 | 97.50 |
| Negation | 1,440 | 86.11 | 97.64 |

Left or right on COCO photos, each paired with its mirror image (chance is 50%):

| Image set | Whole image (%) | Region readout (%) |
| --- | ---: | ---: |
| Set B, 98 reviewed sources | 51.53 | 93.37 |
| Set C, 100 held-out sources | 47.00 | 89.00 |

On Set B the caption naming both objects beats a caption with one object replaced in 86.48% of 392 trials, so the objects are mostly recognised while their left/right order is not.

Prompt language on the same 10,000 CIFAR-100 images:

| Prompt | Top-1 (%) |
| --- | ---: |
| English | 64.48 |
| Vietnamese, with diacritics | 5.10 |
| Vietnamese, without diacritics | 4.05 |
| English sentence, Vietnamese class name | 5.44 |
| Vietnamese sentence, English class name | 55.10 |
| Bilingual | 54.95 |

All numbers are computed from saved per-sample scores and predictions and can be re-checked with the audit commands below.

## Demo

```bash
python demo/app.py                    # web demo at http://127.0.0.1:7860 (add --device cpu without a GPU)
python demo/app.py classify path/to/image.jpg cat dog "red car"
python demo/app.py spatial --count 5
```

The web demo has two tabs. "Zero-shot classification" ranks your labels for an uploaded image. "Left or right?" tests a COCO Set B image (or your own image and two object names) together with its mirrored copy: scoring the whole image with "an image of A to the left of B" usually gives the same answer for both, while the region readout, which scores each object in the left and right halves, follows the swap. The demo runs locally and needs no extra packages.

## Repository layout

```text
demo/             local web demo (app.py, index.html)
configs/          experiment configurations, fixed before each run
docs/             experiment protocols (Vietnamese), written before inference
reports/          final report (PDF)
results/          one folder per run: config, protocol copy, scores, predictions, metrics,
                  manifest with SHA-256 of every input, and a source code snapshot
reviews/          frozen human review sheets for the COCO sets and the Vietnamese class names
tests/            unit tests
vlm_probe/        source code
  dataset_adapters/     CIFAR-100, Flowers102, Oxford-IIIT Pet, DTD, Food-101
  model_adapters/       CLIP ViT-B/32 through OpenCLIP
  probing/              synthetic counting, spatial, negation and fine-grained probes
  category_study/       class name versus class name plus category on CIFAR-100
  depth/                follow-up probes, COCO Sets A and B
  prompt_study/         seven prompt templates and prompt ensembles
  vietnamese_study/     Vietnamese and mixed-language prompts, tokenizer statistics
  spatial_diagnostics/  region readout, recognition control, ablation, held-out Set C
```

## Setup

The results in this repository were produced on Windows 11 with an NVIDIA RTX 3050 Laptop GPU (4 GB), Python 3.10 and CUDA 12.1.

```bash
conda create -n clip-probe python=3.10 -y
conda activate clip-probe
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Reproducing the results

Datasets, COCO images and the checkpoint are downloaded on first use into `data/` and `models/` and checked against fixed SHA-256 or MD5 values. The full pipeline downloads about 7.3 GB (about 15 GB of disk space after extraction) and took about two hours on the GPU above. Every run writes a new folder under `results/` and refuses to overwrite an existing one, so move the committed folder away (or pass another `--run-name`) before running a stage again.

Run the stages in this order from the repository root:

```bash
# 1. Zero-shot classification on five datasets
python -m vlm_probe --config configs/clip_b32_cifar100.json --run-name full_cifar100_clip_b32_v1
python -m vlm_probe --config configs/clip_b32_flowers102.json --run-name full_flowers102_clip_b32_v2
python -m vlm_probe --config configs/clip_b32_oxford_pet.json --run-name full_oxford_pet_clip_b32_v3
python -m vlm_probe --config configs/clip_b32_dtd.json --run-name full_dtd_clip_b32_v3
python -m vlm_probe --config configs/clip_b32_food101.json --run-name full_food101_clip_b32_v3

# 2. Synthetic probes and the CIFAR-100 category study
python -m vlm_probe.probing --run-name full_probing_clip_b32_v1
python -m vlm_probe.category_study --run-name full_cifar100_category_v1

# 3. Follow-up probes (synthetic scenes and COCO Set A)
python -m vlm_probe.depth historical --run-name full_depth_historical_v1
python -m vlm_probe.depth spatial --run-name full_depth_spatial_v1
python -m vlm_probe.depth category --run-name full_depth_category_v1
python -m vlm_probe.depth natural --run-name full_depth_natural_v1

# 4. Prompt templates, Vietnamese prompts and half-canvas scoring
python -m vlm_probe.prompt_study dataset --dataset cifar100 --run-name full_prompt_cifar100_v1
python -m vlm_probe.prompt_study dataset --dataset flowers102 --run-name full_prompt_flowers102_v1
python -m vlm_probe.prompt_study dataset --dataset oxford_pet --run-name full_prompt_oxford_pet_v1
python -m vlm_probe.prompt_study dataset --dataset dtd --run-name full_prompt_dtd_v1
python -m vlm_probe.prompt_study dataset --dataset food101 --run-name full_prompt_food101_v1
python -m vlm_probe.prompt_study probing --run-name full_prompt_probing_v1
python -m vlm_probe.vietnamese_study run-cifar100 --run-name full_vietnamese_cifar100_v1
python -m vlm_probe.spatial_diagnostics mitigate --run-name full_spatial_mitigation_v1

# 5. COCO Set B and region readout
python -m vlm_probe.depth.confirmation run --run-name full_natural_confirmation_v1
python -m vlm_probe.spatial_diagnostics.natural_regions --set exploratory --run-name full_natural_regions_exploratory_v1
python -m vlm_probe.spatial_diagnostics.natural_regions --set confirmation --run-name full_natural_regions_confirmation_v1

# 6. Analyses that use the frozen human reviews
python -m vlm_probe.human_review_followup run
python -m vlm_probe.human_review_iaa run
python -m vlm_probe.spatial_diagnostics.natural_recognition run
python -m vlm_probe.spatial_diagnostics.unseen_holdout run
python -m vlm_probe.spatial_diagnostics.ablation run

# 7. Summaries computed from saved predictions (no inference)
python -m vlm_probe.evidence_matrix run
python -m vlm_probe.final_diagnostics run
```

## Checking saved results

The audits recompute every metric from the saved scores and predictions, check the SHA-256 of every input and compare the code against the snapshot stored with the run. They need the downloaded data but do not run the model.

```bash
python -m vlm_probe.verify results/full_cifar100_clip_b32_v1        # same for the other four datasets
python -m vlm_probe.probing.audit results/full_probing_clip_b32_v1
python -m vlm_probe.category_study.audit results/full_cifar100_category_v1
python -m vlm_probe.depth audit
python -m vlm_probe.depth.confirmation audit --run-name full_natural_confirmation_v1
python -m vlm_probe.extension_artifacts full_prompt_cifar100_v1    # also prompt, mitigation, region and Vietnamese runs
python -m vlm_probe.human_review_followup audit
python -m vlm_probe.human_review_iaa audit
python -m vlm_probe.spatial_diagnostics.natural_recognition audit
python -m vlm_probe.spatial_diagnostics.unseen_holdout audit
python -m vlm_probe.spatial_diagnostics.ablation audit
python -m vlm_probe.evidence_matrix audit
python -m vlm_probe.final_diagnostics audit
```

Unit tests:

```bash
python -m unittest discover -s tests
```

## Data and review notes

- Only the official test splits are used (DTD: partition 1). No model is trained and no prompt is chosen on test results.
- COCO Set A (200 sources) was screened visually before inference but not by independent annotators. Set B (98 of 100 sources kept) was labelled by two annotators, and the held-out Set C (100 sources) by two annotators with adjudication, all without seeing any model score.
- `reviews/` holds the frozen review sheets and their hashes. The image packages shown to reviewers are not redistributed; images are fetched from the original sources when a stage runs.

## Team

Group 5, class DSEB 65A.

| Member | Student ID |
| --- | --- |
| Nguyễn Dương Hiếu | 11230535 |
| Triệu Hải Đăng Trình | 11230597 |
| Trương Hoàng Tùng | 11230601 |
| Nguyễn Đại Quân | 11230586 |
| Đỗ Tuấn Đạt | 11230527 |
| Trần Đình Tuấn Phong | 11230581 |

## License

Apache License 2.0, see [LICENSE](LICENSE).
