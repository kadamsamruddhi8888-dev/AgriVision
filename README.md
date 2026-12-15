# AgriVision — Streamlit prototype

A farmer-focused Streamlit starter application for a multi-crop plant-health project.

## 1. Requirements
- Python 3.9 or newer
- Internet connection for installing packages
- VS Code or another code editor

## 2. Run locally (Windows)
Open a terminal in this folder and run:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

If `py` is unavailable, use `python` instead.

## 3. What works in this starter
- Streamlit navigation across Home, AI Disease Scan, Dashboard, My Farm, Crop Library, Farming Guide, Weather & Season, and Help & About.
- JPG/PNG image upload and preview.
- Farmer profile saved in a local SQLite database.
- Scan/observation history saved in a local SQLite database.
- Crop library and general farming checklists.
- Mobile-friendly Streamlit layout.

## 4. AI model status — important
The app does **not** invent disease predictions. The scan page checks for a TorchScript model at:

`models/agrivision_model.pt`

It also expects a matching class-label JSON file for the selected crop, for example:

`models/tomato_labels.json`

The label JSON must be a list in exactly the same class order used during training, e.g.:

```json
["Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy"]
```

The model must accept a 224x224 RGB tensor normalized using ImageNet mean/std and return class logits. If your training pipeline uses different preprocessing, update `predict_with_model()` in `app.py` to match it exactly.

Do not put a model file in this folder unless it is the actual trained and tested model. A sample/placeholder model would produce misleading results.

## 5. Before project demonstration
- Replace the example crop classes with the exact classes in your dataset.
- Connect and test your trained ViT model.
- Validate predictions on unseen images and record actual metrics.
- Review all crop-management guidance with reliable local agricultural sources.
- Add your final project team and guide details.
- Do not present this starter as a validated diagnosis tool.

## 6. Deployment
You can deploy the app through Streamlit Community Cloud after putting the project in a GitHub repository. Keep private datasets, API keys, phone numbers, and credentials out of public repositories.
