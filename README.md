# Comparative analysis of deep learning models for TB classification with explainability

Code and results for:
"Comparative Analysis of Deep Learning Models for Tuberculosis Classification
Using Chest X-Ray Images with Explainability", O. Adekoya and B. Aribisala.

## Contents
- `notebooks/` - run in this order:
  1. `01_pooled_training.ipynb` - trains 3 architectures x 3 pipelines (Raw, Class-Weighted, SMOTE) on the pooled 70/10/20 split
  2. `02_lodo_efficientnetb0.ipynb`, `03_lodo_resnet50.ipynb`, `04_lodo_densenet121.ipynb` - leave-one-dataset-out (LODO) external validation, with duplicate screening
  3. `05_pooled_roc_table2_gradcam.ipynb` - Table 2, Figure 2 (ROC) and Figure 3 (Grad-CAM++) from the saved checkpoints
  4. `06_framework_figure.ipynb` - Figure 1
- `results/` - `lodo_results_*.csv` (Table 3), `table2_pooled.csv` (Table 2)
- `figures/` - Figures 1-3
- `figure_inputs/` - the two images used in panel E of Figure 1

Model weights (the 9 pooled checkpoints, `best_<arch>-<pipeline>.pth`, and
`checksums_md5.txt`) are hosted on Zenodo: https://doi.org/10.5281/zenodo.25404205

The 45 LODO checkpoints (about 2 GB) are not included; they are available on request.

## Data
The five chest X-ray datasets are public and are not redistributed here:
- Montgomery and Shenzhen - Jaeger et al., Quant. Imaging Med. Surg., 2014
- TBX11K - Liu et al., CVPR 2020
- Pakistan - Kiran and Jabeen, Mendeley Data, v2, 2024, https://doi.org/10.17632/8j2g3csprk.2
- Rahman TB Chest X-ray database - Rahman et al., IEEE Access, 2020

The pooled copy used in this study: https://www.kaggle.com/datasets/adekoyaoluwatobi/ct-image-dataset-for-tuberculosis-detection

## Reproducing
1. 1. Install PyTorch 2.10.0 and torchvision 0.25.0, plus numpy, pandas, scikit-learn,
   matplotlib, opencv-python, Pillow, scikit-image, imagehash and grad-cam
   (Grad-CAM++). The notebooks were run on Kaggle; other versions of the
   remaining packages are likely to work but were not tested.
2. Point the dataset paths in each notebook to your copy of the data.
3. Pooled split: `random_state=42`; 10,398 images, test set 2,081. The split depends on
   file order, so check yours: the md5 of the sorted test paths should be
   `46bf275085e09ee495b47fe0fec83f35`. If it differs, your file order differs and
   your split will too.
4. Models were trained once without a fixed random seed, so retraining gives slightly
   different numbers. Use the provided checkpoints to reproduce the paper's tables and figures.
5. Table 2 was recomputed from the saved checkpoints in `05_pooled_roc_table2_gradcam.ipynb`.
   The table printed at the end of `01_pooled_training.ipynb` differs slightly (for example,
   AUC 0.9995 instead of 0.9993 for EfficientNet-B0 with Class-Weighted training) because of
   the missing seed. The paper reports the checkpoint values.
6. Verify downloaded checkpoints with `md5sum -c checksums_md5.txt`.
7. Duplicate screening (perceptual hash plus structural similarity) was applied only in the LODO
   notebooks; the pooled stage used all 10,398 images.

## License
Code: MIT. Model weights: CC BY 4.0.

## Citation
Code: [Zenodo code DOI to be added after the release]
Weights: https://doi.org/10.5281/zenodo.25404205