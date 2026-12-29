# Prototype influence in hippocampal MRI segmentation

Habib Hamam · Université de Moncton · Version 1.0.0

This software audits the reported PG-Swin seed comparisons and tests three mathematical results in a separate small implementation experiment. It examines whole-branch removal, a bound on single-prototype deletion and the separation of outer contour errors from regional label exchanges.

Habib Hamam is the sole author of this analysis software. The underlying [PG-Swin model and original summary data](https://github.com/Besma-Mabrouk/PG-Swin-A-Prototype-Guided-Shifted-Window-Transformer/tree/a5e7156ceb46f37af580c5e546b86ab37a28cf39) are credited to Besma Mabrouk and the upstream project. The original article has multiple authors. Neither the upstream source nor the MRI volumes are redistributed. The MIT license covers the new software only. The [Task04 mirror](https://huggingface.co/datasets/MedOtter/msd-hippocampus) provides the public inputs. Cite Simpson et al., arXiv:1902.09063, and Antonelli et al., doi:10.1038/s41467-022-30695-9. Respect upstream terms. OpenAI tools assisted with programming and verification.

## Running the checks

Use a fresh working copy. Running the scripts overwrites derived outputs. Use Python 3.9 with PyTorch 2.8.0 and NumPy 2.0.2 for the CPU experiments. Install PyMuPDF and Matplotlib for digitisation and plots. The statistical analysis was also tested under Python 3.12. Review the pinned upstream files before execution. The driver loads the class definitions from the Python text stored upstream with an ipynb extension.

1. Run python fetch_inputs.py to fetch the two pinned model sources, both numerical tables and 12 image and label pairs. The helper verifies SHA-256. The original run used individually downloaded inputs. Remote availability can vary.
2. Run python stat.py. The supplied points.csv contains digitised coordinates. An optional original fig_seed_level.pdf in this directory enables fresh extraction. The first six rows are anterior and the last six posterior. Method order is baseline, gated, training control, shifted, shifted with prototypes, full. Marker order is an assumed pairing order. Positions 8 through 10 in each full-model row of completed.csv are inferred from moments. The script checks all 120 order-preserving placements per label and computes exact signed ranks. Six of twelve tests require reconstruction. Original case-level bootstrap intervals could not be recomputed.
3. Run python count.py, python pilot.py, python control.py and python evaluate.py in that order. The pilot fits three seeds with the prototype head and three without it. The original training checkpoints are not available. The scripts create new state dictionaries locally. Control parameters for the inactive head are ignored. CPU training may vary across platforms.
4. Run python summary.py and python plots.py to inspect outputs. These can also run on the included tables alone. Use assertions enabled for all checks.

## Interpretation

Each row of voxel.csv is a seed, evaluation crop and channel (0 anterior, 1 posterior) with 40,960 binary decisions. The safe and stable columns count invariance certificates for whole-branch and single-prototype deletion. Flips and fixed count changes and corrections when adding the branch. Single counts changes across both deletions. Full, off and retrained are channel Dice. In region.csv outer counts union errors, swaps counts internal label exchanges, overlap counts double positives before resolution, and union is union Dice.

Eight MRI crops were used for training and four for evaluation. Across three seeds, 35,843 binary decisions changed after whole-branch removal and 62 changes occurred across both single deletions. All 36 regional error identities held. These are repeated measurements on four crops. This pilot tests mathematical predictions and cannot establish clinical benefit or reproduce the original 60 training runs.
