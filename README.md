# 🌿 LeafGuard: Plant Disease Detection System

Upload a photo of a leaf and LeafGuard tells you whether it is healthy or which disease it has, how confident it is, what to do about it, and (with a Grad-CAM heatmap) which part of the leaf it based the decision on.

**Method:** transfer learning with EfficientNetB0 pretrained on ImageNet, fine-tuned on the PlantVillage dataset.

## Project structure

| File | What it does |
|---|---|
| `config.py` | All settings: paths, image size, epochs, learning rates |
| `data.py` | Loads images and splits them into train / validation / test |
| `model.py` | EfficientNetB0 backbone + augmentation + new classification head |
| `train.py` | Two-stage training, saves the model and training curves |
| `evaluate.py` | Test accuracy, per-class precision/recall/F1, confusion matrix |
| `gradcam.py` | Grad-CAM heatmaps (explainability) |
| `treatments.py` | Treatment advice per disease |
| `predict.py` | Predict one image from the command line |
| `app.py` | Streamlit web app |
| `LeafGuard_Colab.ipynb` | Run everything on a free Colab GPU |

## Quick start (recommended: Google Colab)

1. Open [colab.research.google.com](https://colab.research.google.com), upload `LeafGuard_Colab.ipynb`.
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Upload `leafguard.zip` and follow the cells: they download the dataset, train, evaluate and let you download the trained model.

## Running on your own computer

```bash
pip install -r requirements.txt
```

1. **Get the data.** Download [PlantVillage from Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) and unzip it so the class folders sit in `data/PlantVillage/` (for example `data/PlantVillage/Tomato_Early_blight/`). If the zip creates `data/PlantVillage/PlantVillage/`, update `DATA_DIR` in `config.py`.
2. **Train:** `python train.py` (a GPU is strongly recommended; on CPU it can take several hours).
3. **Evaluate:** `python evaluate.py`
4. **Predict one image:** `python predict.py my_leaf.jpg`
5. **Run the app:** `streamlit run app.py` and open the link it prints.

Already trained on Colab? Put the downloaded `models/` folder in this project and go straight to step 5.

## How it works

```
Leaf photo → resize 224×224 → augmentation (training only)
          → EfficientNetB0 (pretrained feature extractor) → feature maps
          → Global Average Pooling → Dropout → Dense + softmax
          → disease class + confidence → treatment advice + Grad-CAM heatmap
```

**Training happens in two stages:**
1. **Head only.** The pretrained backbone is frozen; only the new final layer learns (learning rate 1e-3). This adapts ImageNet features to leaves quickly.
2. **Fine-tuning.** The last 40 backbone layers are unfrozen and trained with a tiny learning rate (1e-5), so the network adjusts to leaf-specific patterns without destroying what it already learned. BatchNorm layers stay frozen for stability.

Early stopping, learning-rate reduction and best-model checkpointing are built in.

## Course concepts used

| Concept from the course | Where it appears |
|---|---|
| RGB images as NumPy arrays `(H, W, 3)` | `predict.prepare()` |
| CNNs and learned filters | EfficientNetB0 backbone |
| Feature maps | Backbone output, visualized by Grad-CAM |
| Pooling | Global Average Pooling layer |
| Transfer learning | ImageNet-pretrained backbone, fine-tuned |
| Image classification | Final softmax layer |
| Data augmentation | Random flips, rotation, zoom, contrast |

## Expected results

Fine-tuned CNNs typically reach **95–99% test accuracy** on PlantVillage. Your exact numbers appear in `reports/classification_report.txt` after running `evaluate.py`.

**Important limitation for your defense:** PlantVillage photos are taken in a lab, one leaf on a plain background. Accuracy on real field photos (cluttered backgrounds, several leaves, varied lighting) is usually much lower. Testing on your own photos of local crops and reporting the gap is a strong point to discuss.

## Possible extensions

- Export to TensorFlow Lite for an offline mobile app
- Disease severity estimation (mild / moderate / severe)
- Fine-tune on your own field photos to close the lab-to-field gap
- Arabic interface for local farmers

*Treatment advice is general and educational. It does not replace an agricultural expert.*
