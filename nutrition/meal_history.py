import sqlite3
from datetime import datetime


# ============================================================
# DATABASE PATH
# ============================================================

DB_PATH = r"C:\Users\91895\Downloads\NutriVision_dataset\data\nutrivision.db"


# ============================================================
# CREATE DATABASE / TABLE
# ============================================================

def initialize_database():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS meal_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            food_name TEXT NOT NULL,

            confidence REAL,

            portion_grams REAL,

            calories REAL,

            protein REAL,

            carbs REAL,

            fat REAL,

            meal_percentage REAL,

            created_at TEXT NOT NULL
        )
    """)

    connection.commit()

    connection.close()


# ============================================================
# SAVE MEAL
# ============================================================

def save_meal(
    food_name,
    confidence,
    portion_grams,
    calories,
    protein,
    carbs,
    fat,
    meal_percentage
):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO meal_history (
            food_name,
            confidence,
            portion_grams,
            calories,
            protein,
            carbs,
            fat,
            meal_percentage,
            created_at
        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (

        food_name,
        confidence,
        portion_grams,
        calories,
        protein,
        carbs,
        fat,
        meal_percentage,
        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    ))

    connection.commit()

    connection.close()


# ============================================================
# GET MEAL HISTORY
# ============================================================

def get_meal_history():

    connection = sqlite3.connect(
        DB_PATH
    )

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            id,
            food_name,
            confidence,
            portion_grams,
            calories,
            protein,
            carbs,
            fat,
            meal_percentage,
            created_at

        FROM meal_history

        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    connection.close()

    return rows


# ============================================================
# DELETE ALL HISTORY
# ============================================================

def clear_meal_history():

    connection = sqlite3.connect(
        DB_PATH
    )

    cursor = connection.cursor()

    cursor.execute(
        "DELETE FROM meal_history"
    )

    connection.commit()

    connection.close()