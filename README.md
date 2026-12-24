# Banana Ripeness Classification Using Deep Learning

A deep learning image classification project comparing three models (**Custom CNN**, **MobileNetV2**, and **EfficientNetB0**) to classify bananas into four ripeness stages: `overripe`, `ripe`, `rotten`, and `unripe`. The best-performing model (**EfficientNetB0**) is deployed as a live Streamlit web dashboard for real-time inference.

## Live Demo
- **Streamlit Dashboard:** ## Live Demo
- **Streamlit Dashboard:** (https://banana-ripeness-classification-8q2o3ajrliybdzvzvn79q5.streamlit.app/~/+/#banana-ripeness-classification-dashboard)

## Results Summary (562 Test Images)

| Model | Test Accuracy | Test Loss | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| `custom_cnn` | 0.9324 | — | 0.9325 | 0.9323 |
| `mobilenetv2` | 0.9591 | 0.1087 | 0.9598 | 0.9590 |
| **`efficientnetb0`** | **0.9662** | **0.0706** | **0.9659** | **0.9661** |

- **Selected Model:** `efficientnetb0.keras` (best overall accuracy, lowest test loss, and **100% recall on `unripe`**).

## Dataset
- **Name:** Banana Ripeness Classification Dataset
- **Source / URL:** [Paste your Kaggle / Roboflow dataset URL here]
- **Classes:** `overripe`, `ripe`, `rotten`, `unripe`
- **Test Split:** 562 images (`overripe`: 113, `ripe`: 154, `rotten`: 185, `unripe`: 110)
- **Preprocessing:** Images resized to `224 × 224`, streamed in batches of `16` (`prefetch(1)`). Model-specific `preprocess_input` layers were used for MobileNetV2 and EfficientNetB0.

## Repository Structure
```text
├── app.py                     # Streamlit web dashboard
├── requirements.txt           # Python dependencies
├── efficientnetb0.keras       # Trained EfficientNetB0 model
├── class_names.json           # Class label mapping (optional fallback included in app.py)
├── notebooks/                 # Training & evaluation Colab notebooks
└── outputs/                   # Summary CSVs, confusion matrices & training curves
