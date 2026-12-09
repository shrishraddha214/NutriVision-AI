# NutriVision AI 🍎

### AI-Powered Indian Food Recognition and Nutrition Analysis System

NutriVision AI is an AI-based nutrition analysis application designed to identify Indian food items from images and provide estimated nutritional information. It combines deep learning, food classification, nutritional datasets and a conversational AI assistant to help users understand their food intake.

**Project Status:** Under Development

---

## 1. Problem Statement

Tracking daily food intake and nutritional values can be difficult, particularly for Indian meals containing multiple ingredients and varying portion sizes.

Traditional calorie-tracking applications often require users to manually search for food items and enter nutritional details. This process can be time-consuming and may lead to inaccurate estimates.

NutriVision AI aims to simplify this process through image-based food recognition and automated nutritional estimation.

## 2. Project Objectives

- Identify Indian food items from uploaded images.
- Apply deep learning for automated food classification.
- Estimate calories, protein, carbohydrates and fats.
- Allow users to select their food portion size.
- Provide recipe information and cooking instructions.
- Maintain meal history and nutritional summaries.
- Offer AI-powered conversational nutrition assistance.

## 3. Key Features

### Food Image Recognition
- Upload an image of an Indian food item.
- Identify food using a trained EfficientNet-B0 model.
- Display predicted food classes and confidence scores.
- Support 80 food categories.

### Nutritional Analysis
- Estimate calories, protein, carbohydrates and fats.
- Use IFCT 2017 nutritional data.
- Calculate nutritional values according to the selected portion size.
- Display nutritional information in an understandable format.

### Recipe and Cooking Guide
- Display ingredients and their quantities.
- Show preparation and cooking time.
- Provide step-by-step cooking instructions.
- Present recipe-based nutritional estimates where available.

### Dashboard and Meal History
- Maintain records of analysed meals.
- Display daily nutritional summaries.
- Show calorie and macronutrient information.
- Help users monitor their food intake over time.

### NutriVision AI Assistant
- Conversational nutrition assistance using Google's Gemini API.
- Answer food and nutrition-related questions.
- Provide additional guidance based on user queries.

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| EfficientNet-B0 | Food image classification |
| Streamlit | Web application interface |
| Pandas and NumPy | Data processing |
| IFCT 2017 | Nutritional reference data |
| SQLite | Meal history storage |
| Google Gemini API | Conversational AI assistant |
| Matplotlib | Data visualization |
| Git and GitHub | Version control and source code management |

---

## 5. System Methodology

The application follows these major stages:

1. **Image Input:** The user uploads an image of a food item.
2. **Image Preprocessing:** The image is resized to 224 × 224 pixels and prepared for model input.
3. **Food Classification:** The trained EfficientNet-B0 model predicts the food category.
4. **Prediction Display:** The application displays predicted classes and confidence information.
5. **Portion Selection:** The user confirms the food item and selects the portion size.
6. **Nutrition Estimation:** Nutritional values are retrieved from the available food database and adjusted according to portion size.
7. **Recipe Information:** Relevant ingredients, cooking instructions and preparation details are displayed where available.
8. **Data Storage:** Meal information is stored in the SQLite database.
9. **Dashboard:** Users can review their meal history and nutritional summaries.
10. **AI Assistance:** The Gemini-powered assistant provides conversational nutrition support.

---

## 6. Machine Learning Model

**Model:** EfficientNet-B0

EfficientNet-B0 is used as the primary deep learning model for Indian food image classification.

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | EfficientNet-B0 |
| Number of classes | 80 |
| Input image size | 224 × 224 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Training images | 92,273 |
| Validation images | 19,772 |
| Test images | 19,774 |

### Data Augmentation

The training pipeline uses:
- Random Resized Crop
- Horizontal Flip
- Rotation
- Color Jitter

### Model Evaluation

| Metric | Result |
|---|---:|
| Validation Accuracy | 90.20% |
| Test Accuracy | 90.74% |
| Test Loss | 0.3378 |

These results represent the current evaluation of the trained model on the selected dataset.

---

## 7. Nutritional Calculation

NutriVision AI uses nutritional information from IFCT 2017.

The application estimates energy using the standard macronutrient energy factors:

**Calories = (Protein × 4) + (Carbohydrates × 4) + (Fat × 9)**

The nutritional values are adjusted according to the selected food portion.

Recipe-based estimates are used where applicable. Results should be treated as estimates rather than exact laboratory measurements.

---

## 8. Project Structure

```text
NutriVision-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── recipe_guides.json
├── taxonomy.csv
│
├── data/
│   ├── index.csv
│   └── recipe_database.json
│
├── model/
│   └── class_mapping_80.json
│
├── [Python modules and supporting scripts]
│
└── [Training and evaluation scripts]
```

**Note:** The trained model weights are distributed separately through GitHub Releases. The original training image dataset and other excluded files are not included in the source repository.

---

## 9. Installation and Setup

### Prerequisites

- Python 3.10 or a compatible Python version.
- Git.
- Internet connection.
- Sufficient system memory to load the deep learning model.

### Step 1: Clone the Repository

```bash
git clone https://github.com/shrishraddha214/NutriVision-AI.git
cd NutriVision-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the Trained Model

Download the following files from the project release:

[Download NutriVision AI v1.0.0 Release](https://github.com/shrishraddha214/NutriVision-AI/releases/tag/v1.0.0)

Required files:

- `best_model_80.pth`
- `class_mapping.json`

Rename `class_mapping.json` to:

`class_mapping_80.json`

Place both files inside the `model/` directory.

### Step 5: Configure Gemini API (Optional)

To enable the conversational AI assistant, obtain a Gemini API key and set it as an environment variable.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

Do not upload your actual API key or `.env` file to GitHub.

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## 10. GitHub Repository

**Source Code:**

https://github.com/shrishraddha214/NutriVision-AI

**Trained Model Release:**

https://github.com/shrishraddha214/NutriVision-AI/releases/tag/v1.0.0

---

## 11. Future Scope

- Expand the food recognition model to support additional Indian food categories.
- Improve recognition accuracy across different lighting conditions and food presentations.
- Improve portion-size estimation.
- Enhance nutritional estimation using more detailed ingredient information.
- Introduce personalized meal recommendations.
- Improve dashboard analytics and nutritional tracking.
- Extend the application for broader deployment and accessibility.

---

## 12. Disclaimer

NutriVision AI is an educational and informational project. Food recognition and nutritional values are estimates and should not be considered a substitute for professional dietary or medical advice.

---

**Developed as a Final Year B.Tech CSE (AIML) Project.**
