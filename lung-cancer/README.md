# Lung Cancer Detection System 🩺

This project is a Lung Cancer Detection System that uses Deep Learning and Explainable AI (Grad-CAM) to analyze chest CT scans and highlight potential areas of concern. 

## Features
- **Deep Learning Model**: Utilizes EfficientNet for accurate predictions.
- **Explainable AI (XAI)**: Generates Grad-CAM heatmaps to provide transparency into the model's decision-making.
- **Interactive UI**: Built with Streamlit for an easy-to-use medical-themed interface.

## Project Structure
- `app.py`: The main Streamlit application file.
- `requirements.txt`: List of Python dependencies needed to run the app.
- `lung_cancer_model.keras`: The pre-trained Keras model used for predictions.
- `lung-cancer-testing-images/`: Sample CT scan images for testing the application.

## How to Run

### 1. Prerequisites
Ensure you have Python installed on your system (Python 3.8+ recommended).

### 2. Set Up a Virtual Environment (Recommended)
It is recommended to run the project inside a virtual environment to avoid dependency conflicts. 

**For Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**For macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install the required Python packages using `pip`:
```bash
pip install -r requirements.txt
```

### 4. Run the Application
Start the Streamlit server by running the following command:
```bash
streamlit run app.py
```

### 5. Access the App
Once the server starts, it should automatically open a new tab in your default web browser. If it doesn't, navigate to `http://localhost:8501` in your browser.

## Disclaimer
⚠️ **Medical Disclaimer:** This application is a prototype for educational and demonstration purposes only. It is **not** intended to be a substitute for professional medical advice, diagnosis, or treatment.
