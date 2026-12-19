# Comparative analysis of deep learning models for TB classification (with explainability)

Code, trained models and results for:
"A Comparative Analysis of Deep Learning Models for Tuberculosis Classification
Using Chest X-Ray Images (with Explainability)", O. Adekoya and B. Aribisala.

## Contents
- `notebooks/` run in this order:
  1. `01_pooled_training.ipynb` - trains 3 architectures x 3 pipelines on the pooled 70/10/20 split
  2. `02_lodo_efficientnetb0.ipynb`, `03_lodo_resnet50.ipynb`, `04_lodo_densenet121.ipynb` - leave-one-dataset-out external validation
  3. `05_pooled_roc_table2_gradcam.ipynb` - Table 2, Figure 2 (ROC) and Figure 3 (Grad-CAM++) from the checkpoints
  4. `06_framework_figure.ipynb` - Figure 1
- `checkpoints_pooled/` - the 9 trained pooled models (`best_<arch>-<pipeline>.pth`) and `checksums_md5.txt`
- `results/` - `lodo_results_*.csv` (Table 3), `table2_pooled.csv` (Table 2)
- `figures/` - Figures 1-3
- `figure_inputs/` - the two images used in panel E of Figure 1

## Data
The five chest X-ray datasets are public and are not included here:
Montgomery and Shenzhen, TBX11K, Pakistan, Rahman.
https://www.kaggle.com/datasets/adekoyaoluwatobi/ct-image-dataset-for-tuberculosis-detection

## Reproducing
1. Install the packages (PyTorch 2.10.0, torchvision 0.25.0).
2. Point the dataset paths in each notebook to your copy of the data.
3. Pooled split: `random_state=42`; test set size 2,081, md5 of sorted test paths
   `46bf275085e09ee495b47fe0fec83f35`.
4. Models were trained once without a fixed random seed, so retraining will give
   slightly different numbers. Use the provided checkpoints to reproduce the paper's tables and figures.

## License
Code: MIT. Model weights: CC BY 4.0.

