# NutriVision AI 🍎

### AI-Powered Indian Food Recognition and Nutrition Analysis System

NutriVision AI is an AI-based food recognition and nutrition analysis application designed to help users understand the nutritional value of Indian food through image-based food identification.

The system uses a trained **EfficientNet-B0 deep learning model** to recognize food items from uploaded images and provides nutrition estimates based on food composition data from the **Indian Food Composition Tables (IFCT), 2017**.

The application also includes meal tracking, nutritional dashboards, recipe information, and an AI-powered nutrition assistant.

> **Project Status:** Under Development

---

## 1. Problem Statement

Maintaining a balanced diet requires awareness of daily calorie intake and nutritional consumption. However, manually identifying food items, estimating portion sizes, and calculating nutritional values can be time-consuming and difficult.

Existing food-tracking methods often require users to search for food items and enter nutritional information manually.

NutriVision AI aims to simplify this process through image-based food recognition and nutrition estimation, particularly for Indian food items.

## 2. Project Objectives

- Develop an AI-based system for recognizing Indian food from images.
- Implement a deep learning model for food image classification.
- Estimate calories, protein, carbohydrates, and fats.
- Provide portion-based nutritional calculations.
- Maintain meal history using a database.
- Display nutritional information through an interactive dashboard.
- Integrate an AI-powered assistant for nutrition-related queries.

## 3. Key Features

- **Food Image Recognition:** Identifies Indian food items using EfficientNet-B0.
- **Prediction Confidence:** Displays prediction confidence and alternative top predictions.
- **Portion Selection:** Allows users to select food portions for nutrition estimation.
- **Nutrition Analysis:** Estimates calories, protein, carbohydrates, and fats.
- **Recipe Information:** Provides ingredients, preparation time, cooking time, and cooking instructions where available.
- **Meal History:** Stores previously analysed meals.
- **Nutrition Dashboard:** Presents nutritional information and consumption trends.
- **AI Nutrition Assistant:** Uses Google's Gemini API to support nutrition-related conversations.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend / Application | Streamlit |
| Deep Learning Framework | PyTorch |
| Image Classification Model | EfficientNet-B0 |
| Nutrition Data | IFCT 2017 |
| Database | SQLite |
| AI Assistant | Google Gemini API |
| Data Processing | Pandas, NumPy |
| Version Control | Git and GitHub |

## 5. System Methodology

The application follows this workflow:

1. **Image Upload:** The user uploads an image of an Indian food item.
2. **Image Preprocessing:** The image is resized and transformed into the required input format.
3. **Food Classification:** The trained EfficientNet-B0 model predicts the food category.
4. **Prediction Display:** The application displays the predicted food item, confidence, and alternative predictions.
5. **Portion Selection:** The user confirms the food item and selects a portion.
6. **Nutrition Estimation:** Nutritional values are estimated using available food composition data and portion information.
7. **Meal Storage:** Analysed meals can be saved in the SQLite database.
8. **Dashboard Analysis:** Users can review their meal history and nutritional information.
9. **AI Assistance:** The Gemini-powered assistant provides conversational nutrition support.

## 6. Model Information

NutriVision AI uses a trained **EfficientNet-B0** model for Indian food image classification.

- Input image size: 224 × 224 pixels
- Number of food classes: 80
- Training framework: PyTorch
- Validation accuracy: 90.20%
- Test accuracy: 90.74%

Gemini is used separately as the conversational AI assistant; it is not the food image classification model.

## 7. Nutrition Calculation

The application uses food composition information from IFCT 2017.

Calorie estimation follows the standard macronutrient energy calculation:

- Protein: 4 kcal/g
- Carbohydrates: 4 kcal/g
- Fat: 9 kcal/g

**Formula:**

Calories = (Protein × 4) + (Carbohydrates × 4) + (Fat × 9)

Nutritional values are scaled according to the selected portion.

## Trained Model

Download the trained EfficientNet-B0 model and class mapping from the [v1.0.0 Release](https://github.com/shrishraddha214/NutriVision-AI/releases/tag/v1.0.0).

1. Download `best_model_80.pth`.
2. Download `class_mapping.json`.
3. Rename `class_mapping.json` to `class_mapping_80.json`.
4. Place both files inside the project's `model/` directory.

The application supports 80 Indian food classes.

## 8. Project Structure

```text
NutriVision-AI/
│
├── app.py
├── data/
│   ├── index.csv
│   └── recipe_database.json
│
├── model/
├── nutrition/
├── nutrivision_model/
├── nutrivision_model_v2/
│
├── recipe_guides.json
├── taxonomy.csv
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: Some model weights, datasets, and other large files are excluded from the GitHub repository.*

## 9. Future Scope

- Expand the food classification dataset.
- Improve recognition of visually similar Indian food items.
- Enhance portion-size estimation.
- Improve nutritional accuracy through better food-data mapping.
- Add personalised dietary recommendations.
- Improve dashboard analytics and visualisations.
- Enhance AI assistant capabilities.

## 10. Project Repository

**GitHub:** https://github.com/shrishraddha214/NutriVision-AI

## Disclaimer

NutriVision AI provides estimated nutritional information for educational and informational purposes. Its predictions and nutritional estimates should not be treated as a substitute for professional dietary or medical advice.

---

**Developed as a Final Year B.Tech Computer Science and Engineering (Artificial Intelligence and Machine Learning) Project.**
