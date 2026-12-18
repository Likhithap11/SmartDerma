# SmartDerma – AI Powered Skin Assistant

**Research Title:** *SmartDerma: An Explainable Deep Learning Framework for Skin Lesion Segmentation and Multi-Class Classification*

SmartDerma is an open-source final-year B.Tech CSE major project integrating **U-Net** skin lesion segmentation, **ResNet50** seven-class classification, and **Grad-CAM** visual explainability using the **ISIC 2018 Challenge** datasets.

> **Medical Disclaimer:** SmartDerma is an experimental AI-assisted skin lesion analysis research prototype. It is not a clinically validated diagnostic system and is not a substitute for professional medical evaluation. Model scores and Grad-CAM heatmaps cannot confirm or rule out skin cancer or other diseases.

---

## 1. Local Setup (Windows PowerShell / CMD)

### Prerequisites
- Python 3.10 or 3.11
- Node.js 18+ and npm

### Step 1: Create Python Virtual Environment & Install Backend Dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

### Step 2: Place Existing Model Checkpoints (No Retraining Required)
Place your trained checkpoints at:
- `models/weights/unet_best.pth`
- `models/weights/classifier_best.pth`

*(If they are not placed yet, the application still runs cleanly and displays **"Model not available"** instead of generating fake predictions.)*

### Step 3: Start FastAPI Backend
```powershell
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Verify API docs at: `http://localhost:8000/docs`

### Step 4: Start React Frontend (New Terminal)
```powershell
npm install
npm run dev
```
Open in browser: `http://localhost:3000`

---

## 2. Automated Backend Tests
```powershell
.venv\Scripts\activate
pytest backend/tests/test_api.py -v
```

---

## 3. Training & Evaluation on Google Colab GPU (Free Tier)

1. Open Google Colab and enable **Runtime -> Change runtime type -> T4 GPU**.
2. Upload your project directory to Google Drive or Colab workspace.
3. Download official ISIC 2018 Task 1 and Task 3 datasets from `https://challenge.isic-archive.com/data/` and extract into `data/isic2018_task1/` and `data/isic2018_task3/`.
4. Run dataset verification & lesion-group-aware splitting:
   ```bash
   pip install -r requirements.txt
   python -m ml.prepare_datasets
   ```
5. Train U-Net (saves `models/weights/unet_best.pth`):
   ```bash
   python -m ml.train_unet
   ```
6. Train ResNet50 (saves `models/weights/classifier_best.pth`):
   ```bash
   python -m ml.train_classifier
   ```
7. Run evaluation & paired comparative analysis:
   ```bash
   python -m ml.evaluate
   ```
8. Download `unet_best.pth`, `classifier_best.pth`, and `outputs/` to your local machine to inspect real measured metrics and run live inference.
