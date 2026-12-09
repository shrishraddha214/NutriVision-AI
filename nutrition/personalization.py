# ============================================================
# NUTRIVISION AI - PERSONALIZED NUTRITION
# ============================================================

def calculate_bmi(weight_kg, height_cm):
    """
    Calculate BMI from weight and height.
    """

    height_m = height_cm / 100

    if height_m <= 0:
        return None

    bmi = weight_kg / (height_m ** 2)

    return round(bmi, 2)


def get_bmi_category(bmi):
    """
    Return BMI category.
    """

    if bmi < 18.5:
        return "Underweight"

    elif bmi < 25:
        return "Normal"

    elif bmi < 30:
        return "Overweight"

    else:
        return "Obesity"


def calculate_daily_calories(
    weight_kg,
    height_cm,
    age,
    gender,
    activity_level
):
    """
    Estimate daily calorie requirement using
    Mifflin-St Jeor equation.
    """

    if gender.lower() == "male":

        bmr = (
            10 * weight_kg
            + 6.25 * height_cm
            - 5 * age
            + 5
        )

    else:

        bmr = (
            10 * weight_kg
            + 6.25 * height_cm
            - 5 * age
            - 161
        )

    activity_multipliers = {

        "sedentary": 1.2,

        "light": 1.375,

        "moderate": 1.55,

        "active": 1.725,

        "very active": 1.9
    }

    multiplier = activity_multipliers.get(
        activity_level.lower(),
        1.2
    )

    daily_calories = bmr * multiplier

    return round(daily_calories)


def calculate_meal_percentage(
    meal_calories,
    daily_calories
):
    """
    Calculate what percentage of daily
    calories the meal represents.
    """

    if daily_calories <= 0:
        return 0

    percentage = (
        meal_calories / daily_calories
    ) * 100

    return round(percentage, 1)


def nutrition_message(
    meal_calories,
    daily_calories
):
    """
    Generate a simple informational
    meal-calorie message.
    """

    percentage = calculate_meal_percentage(
        meal_calories,
        daily_calories
    )

    if percentage < 20:

        message = (
            "This meal represents a relatively "
            "small portion of the estimated daily "
            "calorie requirement."
        )

    elif percentage < 35:

        message = (
            "This meal represents a moderate portion "
            "of the estimated daily calorie requirement."
        )

    else:

        message = (
            "This meal represents a substantial portion "
            "of the estimated daily calorie requirement."
        )

    return percentage, message