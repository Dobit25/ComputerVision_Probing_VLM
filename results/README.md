# Results

One folder per run. Each run folder holds the configuration and protocol used, the per-sample scores and predictions, `metrics.json`, and `manifest.json` with the SHA-256 of every input and output. The code used for a run is stored as a zip in `source_snapshots/`; audits compare the run against that snapshot. Files named `<run>_audit.json` record a passed audit.

| Folder | Content |
| --- | --- |
| `full_cifar100_clip_b32_v1` | CIFAR-100 zero-shot classification, 10,000 test images |
| `full_flowers102_clip_b32_v2` | Flowers102, 6,149 test images |
| `full_oxford_pet_clip_b32_v3` | Oxford-IIIT Pet, 3,669 test images |
| `full_dtd_clip_b32_v3` | DTD test partition 1, 1,880 images |
| `full_food101_clip_b32_v3` | Food-101, 25,250 test images |
| `full_probing_clip_b32_v1` | Synthetic counting, spatial and negation probes; CIFAR-100 fine-grained diagnostic |
| `full_cifar100_category_v1` | CIFAR-100 with class name only versus class name plus category |
| `full_depth_historical_v1` | Recomputation of earlier probe metrics from saved scores |
| `full_depth_spatial_v1` | Controlled synthetic spatial interventions |
| `full_depth_category_v1` | Eight paired category conditions on CIFAR-100 |
| `full_depth_natural_v1` | COCO Set A (200 sources and their mirrored copies) |
| `full_prompt_*_v1` | Seven prompt templates and prompt ensembles on each dataset and on the probes |
| `full_vietnamese_cifar100_v1` | Vietnamese and mixed-language prompts on CIFAR-100 |
| `full_spatial_mitigation_v1` | Half-canvas scoring on the synthetic spatial scenes |
| `full_natural_confirmation_v1` | COCO Set B (100 sources), whole-image scores |
| `full_natural_regions_exploratory_v1` | Region readout on Set A |
| `full_natural_regions_confirmation_v1` | Region readout on Set B |
| `human_review_followup_v1` | Set B results before and after the R1 review (98 kept sources) |
| `human_review_iaa_set_b_v1` | Agreement between the two Set B annotators and results on their consensus set |
| `full_natural_recognition_v1` | Recognition control: true caption against a foil caption on Set B |
| `full_natural_unseen_holdout_v1` | Held-out COCO Set C (100 new sources), run once after the review was frozen |
| `full_spatial_ablation_v1` | Cropping ablation, oracle boxes and swapped regions on Sets A and B |
| `evidence_matrix_v1` | Counting, negation and Pet summaries recomputed from saved predictions |
| `final_diagnostics_v1` | Counting, negation and Vietnamese diagnostics recomputed from saved scores |
| `extension_audits/` | Audit records for the prompt, Vietnamese, half-canvas and region runs |
| `depth_natural_selection_v1` | Frozen COCO Set A selection |
| `natural_confirmation_selection_v1` | Frozen COCO Set B selection |

Run and audit commands are listed in the main [README](../README.md).
