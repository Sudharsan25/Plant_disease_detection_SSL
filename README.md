# Self-Supervised Learning for Plant Disease Classification

> M.S. capstone project · University at Buffalo, SUNY · Sudharsan S

This project compares four self-supervised learning (SSL) methods as pretraining for plant-leaf disease classification: a SimCLR-style contrastive model, MoCo v2, BYOL and DINO. Each model is pretrained on unlabelled leaf images, then evaluated twice on a labelled set: once with the encoder frozen (a linear head only) and once with the whole network fine-tuned.

Everything lives in one notebook, [`ssl_plant_disease_detection.ipynb`](ssl_plant_disease_detection.ipynb): data loading, augmentations, pretraining, fine-tuning, diagnostics and comparison.

## Summary

- **Setup:** 18,313 unlabelled and 15,158 labelled images (43 classes). Each method is pretrained for 10 epochs, then trained for 10 epochs with a frozen encoder and 10 more with the encoder unfrozen.
- **Best frozen features:** DINO (ViT-Small), at 52.8% head accuracy, ahead of MoCo (39.2%), the SimCLR-style model (36.9%) and BYOL (17.2%).
- **Best after full fine-tuning:** MoCo, at 92.9%.
- **BYOL's frozen features were uninformative.** Its two views of an image have a cosine similarity of 0.9996 and its frozen head never rises above 17.2%. Likely causes are representation collapse and an input-preprocessing mismatch between pretraining and evaluation (see [Limitations](#limitations-and-next-steps)).
- **Caveat:** accuracies are measured on the training batches. Held-out evaluation is listed under [Limitations and next steps](#limitations-and-next-steps).

| Method | Backbone | Head only (frozen) | Full fine-tuning | Positive-pair similarity |
|---|---|---|---|---|
| SimCLR-style | ResNet18 | 36.9% | 85.1% | 0.884 |
| MoCo v2 | ResNet18 | 39.2% | **92.9%** | 0.923 |
| BYOL | ResNet18 | 17.2% | 87.5% | 0.9996 |
| DINO | ViT-Small/16 | **52.8%** | 86.1% | 0.914 |

*Accuracy after epoch 10 of each phase, on training batches. Similarity is the mean cosine similarity between two augmented views of the same image.*

## Pipeline

```mermaid
flowchart LR
    A["Unlabelled leaf images<br/>18,313"] --> B["SSL pretraining<br/>SimCLR-style, MoCo v2, BYOL, DINO<br/>10 epochs each"]
    B --> C["Pretrained encoder"]
    L["Labelled images<br/>15,158 images, 43 classes<br/>80 / 10 / 10 split"] --> D
    C --> D["Phase 1: head only<br/>frozen encoder, linear classifier"]
    D --> E["Phase 2: full fine-tuning<br/>encoder and head trained together"]
    E --> F["Compare loss, accuracy<br/>and embedding diagnostics"]
```

## Data

The images come from the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset) (Mohanty et al., 2016), used here as a pre-split version. The dataset is not included in this repository. The notebook expects two folders:

| Folder | Content | Size |
|---|---|---|
| `data/labeled_data/` | One sub-folder per class (`ImageFolder` layout) | 15,158 images, 43 classes |
| `data/unlabeled_data/` | Flat folder of images used for pretraining, labels ignored | 18,313 images (jpg and png) |

**Labelled split.** Images are resized to 224 and centre-cropped to 224 × 224, then split at random (seed 42) into 12,128 training, 1,515 validation and 1,515 test images. Batch size is 128.

**Pixel statistics.** Sampled RGB histograms were checked for both sets before training. The unlabelled set has a large spike of near-black pixels in the blue channel, which points to dark regions such as backgrounds or padding.

| Unlabelled set | Labelled set |
|---|---|
| <img src="Model_evaluation/unlabelled_data.png" alt="Sampled RGB pixel histograms for the unlabelled images" width="380"> | <img src="Model_evaluation/labelled_data.png" alt="Sampled RGB pixel histograms for the labelled images" width="380"> |

## Methods

### Augmentation

| Method | Views per image | Augmentations |
|---|---|---|
| SimCLR-style, MoCo v2 | 2 | Random resized crop (224, scale 0.2 to 1), horizontal flip, colour jitter (p = 0.8), random grayscale (p = 0.2), Gaussian blur |
| BYOL | 2 (made inside the library) | Notebook: random resized crop (224, scale 0.2 to 1), flip, ImageNet normalisation. The library then applies its own defaults: colour jitter (p = 0.3), grayscale (p = 0.2), flip, blur (p = 0.2), random resized crop and a second normalisation |
| DINO | 8 (2 global, 6 local) | Global crops of 224 (scale 0.4 to 1) with flip, colour jitter and blur; local crops of 96 (scale 0.05 to 0.4) |

### Models and training setup

| | SimCLR-style | MoCo v2 | BYOL | DINO |
|---|---|---|---|---|
| Backbone | ResNet18, random init | ResNet18, random init | ResNet18, random init | ViT-Small, patch 16, random init |
| Objective | Cosine similarity of positive pairs | InfoNCE with a queue of 16,384 negatives | Online network predicts a momentum target | Student–teacher distillation, 65,536-dim head |
| Optimiser | SGD, lr 0.1, momentum 0.9, weight decay 1e-4 | SGD, lr 0.03, momentum 0.9, weight decay 1e-4 | Adam, lr 3e-4 | AdamW, lr 1e-4, weight decay 0.04 |
| Key settings | Projection head 512 → 512 → 64, mixed precision | Embedding dim 64, momentum 0.99, temperature 0.2 | Projection 64, hidden 512, EMA decay 0.99, mixed precision | Teacher momentum 0.996, teacher temperature 0.04 → 0.07, mixed precision |
| Batch size | 128 | 128 | 128 | 32 |
| Pretraining epochs | 10 | 10 | 10 | 10 |

All models were trained in Google Colab on an NVIDIA A100 (40 GB). Checkpoints were saved after every epoch to Google Drive and are not part of this repository.

*Note on "SimCLR-style".* The model follows SimCLR's two-view setup and projection head, but its loss only pulls the two views of an image together. It has no negative pairs, unlike the contrastive loss of the original paper. It is labelled "SimCLR-style" throughout for that reason.

### Fine-tuning protocol

Every pretrained encoder is evaluated the same way, with cross-entropy loss and a new linear classifier over the 43 classes:

1. **Head only.** The encoder is frozen and only the linear head trains for 10 epochs with Adam at lr 1e-3. This measures how linearly separable the pretrained features already are.
2. **Full fine-tuning.** The encoder is unfrozen and trains together with the head for 10 epochs with Adam at lr 1e-4. This measures how well each initialisation adapts when everything can change.

## Pretraining results

The four losses are not comparable in value, since each method defines its own objective. What matters is the shape of each curve. Time per epoch is comparable.

| Pretraining loss | Time per epoch |
|---|---|
| <img src="Model_evaluation/pretraining_loss_curves.png" alt="Pretraining loss curves for the four methods" width="380"> | <img src="Model_evaluation/Pretraining_times.png" alt="Pretraining time per epoch for the four methods" width="380"> |

- **SimCLR-style:** the loss drops from about 0.025 to nearly zero within a few epochs. With no negative pairs there is nothing stopping the objective from being satisfied trivially.
- **MoCo v2:** the loss falls from 7.5 to about 6.9 and then holds roughly flat as the queue fills.
- **BYOL:** the loss falls from 1.76 to about 0.4.
- **DINO:** the loss falls from 10.4 to about 8.9, a small drop from the uniform-prediction level of about 11.1 (ln 65,536).
- **Cost per epoch:** about 410 s for SimCLR-style and MoCo, about 130 s for DINO and about 29 s for BYOL.

## Embedding diagnostics

Two augmented views of the same image should map to nearby points. Two checks were run on each encoder: the cosine similarity of 1,000 positive pairs, and a t-SNE plot of 500 images with both views shown.

| Method | Positive-pair similarity | t-SNE (view 1 and view 2) |
|---|---|---|
| SimCLR-style | <img src="Model_evaluation/SimCLR_PairSimilarities.png" alt="SimCLR-style positive-pair cosine similarity histogram" width="300"><br>mean 0.884 | <img src="Model_evaluation/SimCLR_TSNE.png" alt="SimCLR-style t-SNE" width="260"> |
| MoCo v2 | <img src="Model_evaluation/Moco_pair_similarities.png" alt="MoCo positive-pair cosine similarity histogram" width="300"><br>mean 0.923 | <img src="Model_evaluation/Moco_TSNE.png" alt="MoCo t-SNE" width="260"> |
| BYOL | <img src="Model_evaluation/BYOL_pair_similarities.png" alt="BYOL positive-pair cosine similarity histogram" width="300"><br>mean 0.9996 | <img src="Model_evaluation/BYOL_TSNE.png" alt="BYOL t-SNE" width="260"> |
| DINO | <img src="Model_evaluation/DINO_pair_similarities.png" alt="DINO positive-pair cosine similarity histogram" width="300"><br>mean 0.914 | <img src="Model_evaluation/DINO_TSNE.png" alt="DINO t-SNE" width="260"> |

- **Views land together for every method.** In all four t-SNE plots, the two views of an image sit next to each other.
- **BYOL's similarity is suspiciously high.** Every pair scores between 0.995 and 1.000, which means the encoder maps almost every image to almost the same point, as in representation collapse. This check used un-normalised inputs while BYOL was pretrained on normalised ones, so part of the effect may come from that mismatch.
- **t-SNE does not show it.** It preserves local neighbourhoods and rescales distances, so the BYOL plot looks as spread out as the others. The similarity histogram and the frozen-head accuracy are what reveal the problem.
- **SimCLR-style has a small group of low-similarity pairs** (roughly 0.25 to 0.5) beside the main peak near 0.9, so its features are not uniformly collapsed.

## Fine-tuning results

### Phase 1: head only (frozen encoder)

| Accuracy | Loss |
|---|---|
| <img src="Model_evaluation/FineTuning_headACC.png" alt="Head-only accuracy per epoch for the four methods" width="380"> | <img src="Model_evaluation/FineTuning_headLOSS.png" alt="Head-only loss per epoch for the four methods" width="380"> |

| Method | Loss, epoch 10 | Accuracy, epoch 10 |
|---|---|---|
| DINO | 1.673 | **52.8%** |
| MoCo v2 | 2.249 | 39.2% |
| SimCLR-style | 2.474 | 36.9% |
| BYOL | 3.321 | 17.2% |

BYOL's accuracy sits at 17.2% from epoch 2 onward and its loss barely moves, which is consistent with a head that cannot separate classes because the features carry almost no information.

### Phase 2: full fine-tuning

| Accuracy | Loss |
|---|---|
| <img src="Model_evaluation/FineTuning_featACC.png" alt="Full fine-tuning accuracy per epoch for the four methods" width="380"> | <img src="Model_evaluation/FineTuning_featLoss.png" alt="Full fine-tuning loss per epoch for the four methods" width="380"> |

| Method | Loss, epoch 10 | Accuracy, epoch 10 |
|---|---|---|
| MoCo v2 | 0.230 | **92.9%** |
| BYOL | 0.401 | 87.5% |
| DINO | 0.399 | 86.1% |
| SimCLR-style | 0.443 | 85.1% |

## What the results show

1. **DINO learned the most useful frozen features.** With the encoder frozen, a linear head reached 52.8% on DINO features, against 36.9% to 39.2% for the two ResNet methods trained with comparable budgets. DINO also trained about three times faster per epoch than SimCLR-style and MoCo. Its backbone is a different architecture, so the gap mixes method and backbone.
2. **MoCo adapts best.** After full fine-tuning it leads by about 5 points.
3. **Full fine-tuning narrows the gap and hides the pretraining.** With every weight free to change for 10 epochs, the four models end within 85% to 93%, and BYOL recovers to 87.5% from collapsed features. This phase mostly reflects how well each network trains on labelled data. Without a from-scratch baseline, it cannot show how much the pretraining helped.
4. **BYOL's result is not conclusive.** Its frozen features were uninformative, and the cause is not isolated. Representation collapse is one candidate. A preprocessing mismatch is another: BYOL was pretrained on normalised inputs (normalised a second time by the library) but evaluated on raw 0–1 images. The same mismatch applies to DINO, so its frozen-head accuracy may be understated.
5. **Frozen-head accuracy is the fairer test of pretraining quality** in this study, because the encoder cannot change during that phase.

## Limitations and next steps

**Limitations**

- **Accuracy is measured on training batches.** The validation and test splits are created but never evaluated, so the numbers say how well each model fits the training data and not how well it generalises.
- **No baseline.** A randomly initialised network trained on the same split, with and without ImageNet weights, is missing.
- **The comparison is not controlled.** The methods use different backbones (ResNet18 and ViT-Small), optimisers and learning rates, and each was pretrained for only 10 epochs. DINO's loss was configured for a 100-epoch schedule but run for 10.
- **The SimCLR-style model has no negative pairs**, so it is not a faithful SimCLR reproduction.
- **Preprocessing differs between pretraining and evaluation for BYOL and DINO.** Both were pretrained on ImageNet-normalised inputs (BYOL's library normalises a second time), while the labelled loader and the diagnostics use un-normalised images. The SimCLR-style model and MoCo were trained and evaluated without normalisation, so they are consistent.
- **Single run.** There is one seed per method and no confidence intervals.

**Next steps**

1. Evaluate every model on the held-out test split.
2. Add the from-scratch and ImageNet-pretrained baselines.
3. Replace the SimCLR-style loss with NT-Xent, which uses negative pairs.
4. Use one preprocessing pipeline for pretraining, fine-tuning and diagnostics, then rerun BYOL and DINO.
5. Train longer, with a shared backbone and matched optimisers.

## Repository contents

| Path | Description |
|---|---|
| `ssl_plant_disease_detection.ipynb` | The full pipeline described above |
| `Model_evaluation/` | The figures used in this report |
| `requirements.txt` | Python dependencies |

**Running the notebook.** It was run in Google Colab on an A100. The first cell installs `lightly` and `byol-pytorch` and clones the upstream [MoCo](https://github.com/facebookresearch/moco) and [DINO](https://github.com/facebookresearch/dino) repositories, whose code the notebook imports. Install the other dependencies with `pip install -r requirements.txt`.

**Known issues in the saved notebook.** A few cells were edited after their outputs were produced and may need small fixes to run top to bottom: the argument order in the SimCLR-style and MoCo similarity calls, a misspelt `cropsshuffle` argument in the DINO data loader, the MoCo constructor argument names, and a "SimCLR" label printed by the MoCo fine-tuning function.

## References

- **PlantVillage:** Mohanty, Hughes and Salathé, *Using deep learning for image-based plant disease detection*, Frontiers in Plant Science, 2016. [DOI](https://doi.org/10.3389/fpls.2016.01419) · [dataset](https://github.com/spMohanty/PlantVillage-Dataset)
- **SimCLR:** Chen, Kornblith, Norouzi and Hinton, *A Simple Framework for Contrastive Learning of Visual Representations*, 2020. [arXiv:2002.05709](https://arxiv.org/abs/2002.05709) · [code](https://github.com/google-research/simclr)
- **MoCo v2:** Chen, Fan, Girshick and He, *Improved Baselines with Momentum Contrastive Learning*, 2020. [arXiv:2003.04297](https://arxiv.org/abs/2003.04297) · [code](https://github.com/facebookresearch/moco)
- **BYOL:** Grill et al., *Bootstrap Your Own Latent*, 2020. [arXiv:2006.07733](https://arxiv.org/abs/2006.07733) · [byol-pytorch](https://github.com/lucidrains/byol-pytorch)
- **SimSiam** (referenced alongside BYOL): Chen and He, *Exploring Simple Siamese Representation Learning*, 2020. [arXiv:2011.10566](https://arxiv.org/abs/2011.10566)
- **DINO:** Caron et al., *Emerging Properties in Self-Supervised Vision Transformers*, ICCV 2021. [code](https://github.com/facebookresearch/dino)

<details>
<summary>BibTeX</summary>

```bibtex
@article{Mohanty_Hughes_Salathé_2016,
  title   = {Using deep learning for image-based plant disease detection},
  volume  = {7},
  DOI     = {10.3389/fpls.2016.01419},
  journal = {Frontiers in Plant Science},
  author  = {Mohanty, Sharada P. and Hughes, David P. and Salathé, Marcel},
  year    = {2016},
  month   = {Sep}
}

@article{chen2020simple,
  title   = {A Simple Framework for Contrastive Learning of Visual Representations},
  author  = {Chen, Ting and Kornblith, Simon and Norouzi, Mohammad and Hinton, Geoffrey},
  journal = {arXiv preprint arXiv:2002.05709},
  year    = {2020}
}

@article{chen2020mocov2,
  author  = {Xinlei Chen and Haoqi Fan and Ross Girshick and Kaiming He},
  title   = {Improved Baselines with Momentum Contrastive Learning},
  journal = {arXiv preprint arXiv:2003.04297},
  year    = {2020}
}

@inproceedings{caron2021emerging,
  title     = {Emerging Properties in Self-Supervised Vision Transformers},
  author    = {Caron, Mathilde and Touvron, Hugo and Misra, Ishan and J\'egou, Herv\'e and Mairal, Julien and Bojanowski, Piotr and Joulin, Armand},
  booktitle = {Proceedings of the International Conference on Computer Vision (ICCV)},
  year      = {2021}
}

@misc{grill2020bootstrap,
  title         = {Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning},
  author        = {Jean-Bastien Grill and Florian Strub and Florent Altché and Corentin Tallec and Pierre H. Richemond and Elena Buchatskaya and Carl Doersch and Bernardo Avila Pires and Zhaohan Daniel Guo and Mohammad Gheshlaghi Azar and Bilal Piot and Koray Kavukcuoglu and Rémi Munos and Michal Valko},
  year          = {2020},
  eprint        = {2006.07733},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}

@misc{chen2020exploring,
  title         = {Exploring Simple Siamese Representation Learning},
  author        = {Xinlei Chen and Kaiming He},
  year          = {2020},
  eprint        = {2011.10566},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

</details>
