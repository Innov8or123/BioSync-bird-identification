# BioSync

**A multimodal deep learning system for bidirectional bird species identification via image and audio.**

BioSync identifies 25 common Indian bird species from either a photograph or a recording of a call, and returns the other modality: an image upload yields the species and a bird call, and an audio upload yields the species and a representative image. This repository contains the model training and evaluation notebooks.

## Key results

| Branch | Model                              | Evaluated on              | Accuracy  | Top-3 | Macro F1 |
| ------ | ---------------------------------- | ------------------------- | --------- | ----- | -------- |
| Image  | VGG16, ImageNet-pretrained (Run B) | Test set, 3,001 images    | **99.0%** | 99.7% | 0.990    |
| Audio  | CNN + BiLSTM (`A_full`)            | Validation set, 107 clips | **68.2%** | 79.4% | 0.545    |

Results are from the accompanying paper, with a single run per model.

## System overview

| Direction     | Prediction                        | Returned output                                                                                                            |
| ------------- | --------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Image → audio | VGG16 predicts the species        | A real recording of that species, or a synthetic chirp if none is found                                                    |
| Audio → image | CNN + BiLSTM predicts the species | A Stable Diffusion image if the pipeline is available, otherwise a dataset image, with a placeholder as the final fallback |

The full web application (FastAPI backend on Hugging Face Spaces, React frontend on Vercel) runs inference in under 4 seconds on the CPU backend. Its source code is not part of this repository.

## Contents

| Notebook                                                                       | Task                                       | Models                                                                    |
| ------------------------------------------------------------------------------ | ------------------------------------------ | ------------------------------------------------------------------------- |
| [`notebooks/audio_classification.ipynb`](notebooks/audio_classification.ipynb) | Classify species from 5-second audio clips | CNN + BiLSTM with SE blocks and attention; ablations; MFCC + SVM baseline |
| [`notebooks/image_classification.ipynb`](notebooks/image_classification.ipynb) | Classify species from images               | VGG16 (scratch and pretrained), ResNet50, optional EfficientNet-B0        |

## Repository structure

```
BioSync/
├── notebooks/
│   ├── audio_classification.ipynb
│   └── image_classification.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting started

The notebooks are written for **Google Colab** with a T4 GPU.

1. Open a notebook in Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Edit the paths in the configuration cell.
4. Run the cells from top to bottom.

To run elsewhere, install the dependencies with `pip install -r requirements.txt`, remove the Google Drive mount lines and set local paths.

## Data

Datasets are not included in this repository.

| Modality | Source                                                                                                                          | Size                           | Split                                        |
| -------- | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ | -------------------------------------------- |
| Audio    | [iBC53 Indian Bird Call Dataset](https://www.kaggle.com/datasets/arghyasahoo/ibc53-indian-bird-call-dataset) (A. Sahoo, Kaggle) | 530 clips, 3 to 50 per species | 423 train / 107 validation                   |
| Image    | Curated Indian bird images selected from Wikipedia, including augmented copies                                                  | 30,002 images                  | 24,001 train / 3,000 validation / 3,001 test |

Only species present in both sources were used.

<details>
<summary><b>The 25 species</b></summary>

Asian Green Bee-Eater, Brown-Headed Barbet, Cattle Egret, Common Kingfisher, Common Myna, Common Rosefinch, Common Tailorbird, Coppersmith Barbet, Forest Wagtail, Gray Wagtail, Hoopoe, House Crow, Indian Grey Hornbill, Indian Peacock, Indian Pitta, Indian Roller, Jungle Babbler, Northern Lapwing, Red-Wattled Lapwing, Ruddy Shelduck, Rufous Treepie, Sarus Crane, White-Breasted Kingfisher, White-Breasted Waterhen, White Wagtail

</details>

Arrange the data with one folder per species:

```
audio_dataset/                 image_dataset/
├── <species_1>/               ├── <species_1>/
│   ├── clip001.mp3            │   ├── img001.jpg
│   └── clip002.wav            │   └── img002.jpg
└── <species_2>/               └── <species_2>/
```

Supported formats: `.mp3` and `.wav` for audio; `.jpg`, `.jpeg`, `.png`, `.bmp` and `.webp` for images.

## Method

### Audio

- Input: 128-band log-mel spectrogram (22.05 kHz, 5 s, 216 frames)
- Model: four CNN blocks (32 → 256 channels) with squeeze-and-excitation, a two-layer bidirectional LSTM (hidden size 512), attention pooling and a fully connected classifier
- Augmentation (training only): time stretch, pitch shift, background noise, volume change and time shift
- Split: stratified train/validation (about 80/20), seed 42
- Training: AdamW, cosine annealing with warm restarts, class-weighted cross-entropy with label smoothing, learning rate 3×10⁻⁴, batch size 32, early stopping (patience 15, up to 80 epochs)

| Run              | Description               |
| ---------------- | ------------------------- |
| `A_full`         | Main model                |
| `B_no_aug`       | Without augmentation      |
| `C_no_attention` | Without attention pooling |
| `D_cnn_only`     | Without the LSTM          |
| `E_no_se`        | Without SE blocks         |
| `F_mfcc_svm`     | MFCC + SVM baseline       |

### Image

- Input: 224 × 224 RGB, ImageNet normalisation
- Model: VGG16 with all layers trained and a custom head (25088 → 4096 → 1024 → 25)
- Split: stratified, group-aware 80/10/10 (approximate), with leakage checks
- Training: Adam, cosine annealing, cross-entropy with label smoothing, learning rate 10⁻⁴, batch size 64, 20 epochs

| Run | Architecture                           | ImageNet weights | Augmentation |
| --- | -------------------------------------- | ---------------- | ------------ |
| A   | VGG16 (random initialisation baseline) | No               | Yes          |
| B   | VGG16 (**main model in the paper**)    | Yes              | Yes          |
| C   | VGG16                                  | No               | No           |
| D   | ResNet50                               | Yes              | Yes          |

## Results

### Effect of ImageNet pretraining (test set)

| Metric                            | Random initialisation | ImageNet-pretrained |
| --------------------------------- | --------------------- | ------------------- |
| Top-1 accuracy                    | 74.6%                 | **99.0%**           |
| Top-3 accuracy                    | 90.7%                 | **99.7%**           |
| Macro F1                          | 0.744                 | **0.990**           |
| Clean training accuracy           | 79.3%                 | 99.96%              |
| Training time (20 epochs, T4 GPU) | 7,039 s               | 6,777 s             |

The pretrained model misclassified 30 test images. Its lowest per-class F1 scores were for Indian Grey Hornbill (0.938) and Common Rosefinch (0.970). The randomly initialised network was underfitted within this training budget.

### Audio ablation and baseline (validation set)

| Variant              | Accuracy | Top-3 | Macro F1 | Clean training accuracy |
| -------------------- | -------- | ----- | -------- | ----------------------- |
| Full model           | 68.2%    | 79.4% | 0.545    | 96.2%                   |
| No augmentation      | 73.8%    | 83.2% | 0.611    | 100.0%                  |
| No attention         | 69.2%    | 81.3% | 0.542    | 97.4%                   |
| No SE blocks         | 68.2%    | 82.2% | 0.589    | 84.9%                   |
| No BiLSTM (CNN only) | 74.8%    | 86.0% | 0.635    | 97.4%                   |
| MFCC + SVM baseline  | 54.2%    | 72.9% | 0.391    | n/a                     |

The CNN-only and no-augmentation variants scored higher than the full model. With only 107 validation clips and one run each, these differences should be interpreted with caution. The full model reached its best accuracy at epoch 62, and the gap of about 28 points to clean training accuracy indicates overfitting. Six species had an F1 of zero, five of them with a single validation clip.

## Outputs

Each run saves checkpoints, predictions, per-class metrics, confusion matrices and training curves to the results folder. Summary tables are written to `results_summary.csv` (audio) and `summary.csv` (image).

## Limitations

- The audio dataset is small and imbalanced, and the audio model overfits.
- The audio pipeline has no separate test set: the validation set is used for both checkpoint selection and reporting, so its scores may be optimistic.
- Each model was trained once, so variation across random seeds is not reported.
- Near-duplicate images with different file names cannot be fully excluded from the image splits.
- Stable Diffusion and synthetic audio outputs were not evaluated quantitatively.
- The image copy step saves every file as `.jpg`; files in one folder that differ only by extension would map to the same output, and only one is kept.
- Dependency versions are not pinned, so results may vary between environments.

## Future work

- Expand the dataset to more than 50 species.
- Explore Vision Transformers for images and audio transformers for sound.
- Improve robustness to background noise.
- Repeat experiments over multiple random seeds with larger validation sets.
- Develop a mobile or Progressive Web App version for field use.

## Authors

Vishruth Shetty, Shlok Yadav, Devika Nair, Sanika Desai and Dr. Aparna Bannore  
Department of Computer Engineering, SIES Graduate School of Technology, Nerul, India

## Citation

```bibtex
@inproceedings{shetty2026biosync,
  title     = {BioSync: A Multimodal Deep Learning System for Bidirectional Bird Species Identification via Image and Audio},
  author    = {Shetty, Vishruth and Yadav, Shlok and Nair, Devika and Desai, Sanika and Bannore, Aparna},
  booktitle = {2026 3rd International Conference on Intelligent Algorithms for Computational Intelligence Systems (IACIS)},
  year      = {2026}
}
```
