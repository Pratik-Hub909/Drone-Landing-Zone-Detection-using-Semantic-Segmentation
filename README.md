# Safe Landing Zone Detection for Drones using Semantic Segmentation

A deep learning system that identifies safe landing zones for drones from aerial imagery. A U-Net with a pretrained ResNet34 encoder classifies every pixel as **safe** or **unsafe** for landing. A post-processing pipeline then converts the raw mask into a single, safety-buffered landing coordinate.

> Deep Learning Capstone Project 2026 · Ramdeobaba University, Nagpur

## Overview

Autonomous drones need to choose where to land without human input. GPS waypoints and basic range sensors cannot tell a lawn from a rooftop or a person. This project uses semantic segmentation to understand the terrain pixel by pixel, then applies geometric post-processing to turn that understanding into one landing decision.

**Pipeline**

1. **Data preprocessing:** class regrouping into safe/unsafe, binary mask conversion, caching
2. **Model training:** U-Net (ResNet34 encoder), combined Cross-Entropy + Dice loss
3. **Evaluation:** IoU, precision/recall/F1, confusion matrix, per-image IoU
4. **Landing-zone selection:** connected components, hole-filling, safety-margin erosion, distance-transform landing point

## Results

Evaluated on a held-out test set of 60 images (15% of the dataset), never used in training or validation.

| Metric | Value |
|---|---|
| Best validation IoU | 0.8996 |
| Test IoU | 0.9093 |
| Test loss | 0.1088 |
| Pixel accuracy | 93.66% |
| Mean per-image IoU | 0.9066 (std 0.0605) |

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Unsafe | 0.9011 | 0.8733 | 0.8870 |
| Safe | 0.9502 | 0.9618 | 0.9560 |

**Confusion matrix** (rows = actual, columns = predicted):

  | | Predicted unsafe | Predicted safe |
|---|---|---|
| **Actual unsafe** | 3,911,484 | 567,425 |
| **Actual safe** | 429,357 | 10,820,374 |

About 12.7% of truly unsafe pixels were predicted as safe. This is the more dangerous error direction, and it is the main reason the pipeline enforces a safety margin around detected obstacles.

***Find the images in assets/ folder and documents related to project in docs/ folder

## Dataset

[Semantic Drone Dataset](https://ivc.tugraz.at/research-project/semantic-drone-dataset/) from the Institute of Computer Graphics and Vision, Graz University of Technology: 400 aerial images (6000×4000 px, captured at 5–30 m altitude) with pixel-level masks for 24 classes. A copy is also available on [Kaggle](https://www.kaggle.com/datasets/bulentsiyah/semantic-drone-dataset).

The dataset is **not included** in this repository. The 24 original classes are regrouped into a binary scheme:

- **Safe:** paved-area, grass, gravel, dirt, ar-marker
- **Unsafe:** vegetation, roof, tree, bald-tree, obstacle, wall, person, water, rocks, fence, fence-pole, pool, window, bicycle, car, door, unlabeled

Images and masks are resized to 512×512 and split 70/15/15 (280 train / 60 validation / 60 test) with a fixed seed.

## Method

**Model:** U-Net with a ResNet34 encoder pretrained on ImageNet, built with [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch), producing a 2-channel (safe/unsafe) output.

**Training:** combined Cross-Entropy + Dice loss (0.5 / 0.5), Adam optimizer (lr 1e-4) with ReduceLROnPlateau, 30 epochs, batch size 8, random horizontal/vertical flip augmentation. Training takes about 12 minutes on a Colab GPU.

**Landing-zone pipeline:**

1. **Connected components:** regions smaller than 0.5% of the image area are discarded
2. **Selective hole-filling:** small internal unsafe specks (under 30 px) are treated as noise and filled, so real small obstacles are preserved
3. **Safety-margin erosion:** the safe region is shrunk inward by 15 px as a buffer against model errors
4. **Landing point selection:** a distance transform finds the point farthest from any unsafe pixel, and its clearance (in pixels) is reported

## Repository Structure


├── Deep_Learning_Based_Drone_Safe_Landing_Zone_Detection_Using_Segmentation.ipynb
├── app.py              # Streamlit dashboard
├── requirements.txt
├── assets/             # README images
└── docs/               # report and slides (optional)


## Getting Started

### 1. Run the notebook (Google Colab)

1. Create a folder named `DL_Project` in your Google Drive and upload the dataset `.zip` file to it.
2. Open the notebook in Colab and select a GPU runtime.
3. Run the cells in order. The notebook mounts Drive, unzips the dataset, preprocesses it, trains the model, evaluates it, and runs the landing-zone pipeline.

If you use a different folder name, update the paths in the unzip and model-saving cells.

### 2. Run the dashboard (local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Download the trained weights (`best_model.pth`) from the [Releases](../../releases) page and place the file in the project folder. The dashboard supports image upload with the full landing-zone analysis, and short video clips with frame-by-frame viewing.

## Limitations

- **Missed unsafe terrain:** about 12.7% of unsafe pixels are classified as safe. Erosion only protects against obstacles the model detected.
- **Domain shift:** the model is trained on ~400 images from one region. Imagery from different altitudes, angles, or locations produces noticeably noisier masks.
- **Binary grouping:** every instance of a class is treated the same way (for example, all rocks are unsafe), which is conservative.

## Team

| Name | Roll No. |
|---|---|
| Pratik Tiwari | C1-14 |
| Manas Nandanwar | C1-12 |
| Aryan Gharat | C1-06 |
| Ram Barapatre | C1-15 |

**Project coordinators:** Prof. Snehal Laddhha, Prof. Vikas Gupta
**Institution:** Ramdeobaba University, Nagpur

## Acknowledgements and References

- Dataset: Institute of Computer Graphics and Vision, Graz University of Technology
- O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015
- K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016
- F. Milletari et al., "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation," 3DV 2016 (Dice loss)
