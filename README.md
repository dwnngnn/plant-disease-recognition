# Leaf disease recognition app

The Streamlit app lets you upload a leaf image, view the model's top predictions,
and revisit previous predictions. Prediction history is stored locally in
`results/app_history.sqlite3` and includes the uploaded image.

## Run locally (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/app.py
```

The app opens at `http://localhost:8501`. It uses the ResNet18 checkpoint by
default when available; CNN can be selected on the diagnosis page. Uploaded images
are limited to JPG, JPEG, PNG, or WEBP and 10 MB each.
