
import csv
import re
from pathlib import Path


# --------------------------------------------------
# FILE LOCATION
# --------------------------------------------------

PRODUCTS_FILE = Path(__file__).parent / "data" / "smartskin_products.csv"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def split_values(value):
    """Split CSV fields containing multiple values."""
    if not value:
        return []

    return [
        item.strip().lower()
        for item in re.split(r"[,;|]", str(value))
        if item.strip()
    ]


def normalize(value):
    """Normalize text for comparisons."""
    return str(value or "").strip().lower()


def ingredient_match(allergies, ingredient_text):
    """
    Check whether a user-entered allergy term appears
    in the available ingredient information.
    """
    if not allergies:
        return False

    if not ingredient_text:
        return False

    text = normalize(ingredient_text)

    return any(
        normalize(allergen) in text
        for allergen in allergies
        if normalize(allergen)
    )


# --------------------------------------------------
# LOAD PRODUCT DATABASE
# --------------------------------------------------

def load_products(file_path=PRODUCTS_FILE):
    """Load products from the CSV database."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Product database not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        products = list(reader)

    return products


# --------------------------------------------------
# PRODUCT RECOMMENDATION ENGINE
# --------------------------------------------------

def recommend_products(
    profile,
    category=None,
    top_n=5,
    file_path=PRODUCTS_FILE
):
    """
    Recommend skincare products using:
    - Skin type compatibility
    - Skin concern compatibility
    - Ingredient information
    - Product market preference
    - Allergy conflict screening

    Original product prices and currencies are preserved.
    """

    products = load_products(file_path)

    skin_type = normalize(profile.get("skin_type"))
    concern = normalize(profile.get("main_concern"))

    allergies = split_values(profile.get("allergies", ""))

    preferred_market = normalize(
        profile.get("preferred_market", "both")
    )

    category = normalize(category) if category else None

    recommendations = []

    for product in products:

        # ------------------------------------------
        # CATEGORY FILTER
        # ------------------------------------------

        product_category = normalize(product.get("category"))

        if category and product_category != category:
            continue

        # ------------------------------------------
        # MARKET FILTER
        # ------------------------------------------

        market = normalize(product.get("market_country"))

        if preferred_market not in ("", "both", "all"):
            if market != preferred_market:
                continue

        # ------------------------------------------
        # INGREDIENT INFORMATION
        # ------------------------------------------

        key_ingredients = product.get("key_ingredients", "")
        full_ingredients = product.get("full_ingredients", "")

        ingredient_text = (
            str(key_ingredients or "") + " " +
            str(full_ingredients or "")
        ).strip()

        # Exclude a product only when a supplied allergy term
        # is found in its available ingredient information.
        if ingredient_match(allergies, ingredient_text):
            continue

        ingredient_information_missing = not ingredient_text

        # ------------------------------------------
        # SKIN TYPE SCORE
        # ------------------------------------------

        product_skin_types = split_values(
            product.get("skin_types", "")
        )

        if not product_skin_types:
            skin_score = 0.5
        elif "all" in product_skin_types:
            skin_score = 1.0
        elif skin_type in product_skin_types:
            skin_score = 1.0
        else:
            skin_score = 0.0

        # ------------------------------------------
        # SKIN CONCERN SCORE
        # ------------------------------------------

        product_concerns = split_values(
            product.get("skin_concerns", "")
        )

        if not product_concerns:
            concern_score = 0.5
        elif "all" in product_concerns:
            concern_score = 1.0
        elif concern in product_concerns:
            concern_score = 1.0
        else:
            concern_score = 0.0

        # ------------------------------------------
        # INGREDIENT INFORMATION SCORE
        # ------------------------------------------

        ingredient_score = (
            0.5 if ingredient_information_missing else 1.0
        )

        # ------------------------------------------
        # AVAILABILITY SCORE
        # ------------------------------------------

        availability = normalize(
            product.get("availability_status")
        )

        if "available" in availability or "in stock" in availability:
            availability_score = 1.0
        elif "listed" in availability:
            availability_score = 0.8
        else:
            availability_score = 0.5

        # ------------------------------------------
        # FINAL MATCH SCORE
        # ------------------------------------------

        score = (
            0.35 * skin_score +
            0.30 * concern_score +
            0.20 * ingredient_score +
            0.15 * availability_score
        )

        # ------------------------------------------
        # RECOMMENDATION EXPLANATION
        # ------------------------------------------

        reasons = []

        if skin_score == 1.0:
            reasons.append("Matches your skin type")

        if concern_score == 1.0:
            reasons.append("Matches your skin concern")

        if ingredient_information_missing:
            reasons.append("Ingredient information is incomplete")
        else:
            reasons.append("Ingredient information is available")

        if availability_score < 1.0:
            reasons.append("Check current stock before purchasing")

        # ------------------------------------------
        # PRESERVE ORIGINAL PRICE
        # ------------------------------------------

        original_price = product.get("price", "")
        original_currency = product.get("currency", "")

        # ------------------------------------------
        # SAVE RECOMMENDATION
        # ------------------------------------------

        recommendations.append({
            "product_id": product.get("product_id"),
            "product_name": product.get("product_name"),
            "brand": product.get("brand"),
            "category": product.get("category"),
            "market_country": product.get("market_country"),

            "original_price": original_price,
            "original_currency": original_currency,
            "price_range": product.get("price_range"),

            "key_ingredients": key_ingredients,
            "fragrance_status": product.get("fragrance_status"),

            "availability_status": product.get("availability_status"),
            "purchase_url": product.get("purchase_url"),
            "source_url": product.get("source_url"),
            "last_verified": product.get("last_verified"),

            "match_score": round(score * 100, 2),
            "reasons": reasons,
            "ingredient_information_missing": ingredient_information_missing
        })

    # Highest matching products first
    recommendations.sort(
        key=lambda item: item["match_score"],
        reverse=True
    )

    return recommendations[:top_n]


# --------------------------------------------------
# TEST THE RECOMMENDATION ENGINE
# --------------------------------------------------

if __name__ == "__main__":

    test_profile = {
        "skin_type": "oily",
        "main_concern": "acne",
        "allergies": "",
        "preferred_market": "both"
    }

    results = recommend_products(
        profile=test_profile,
        top_n=5
    )

    print("\nSMARTSKIN AI — PRODUCT RECOMMENDATIONS")
    print("=" * 50)

    if not results:
        print("No matching products found.")

    for number, product in enumerate(results, start=1):

        print(f"\n{number}. {product['product_name']}")
        print(f"Brand: {product['brand']}")
        print(f"Category: {product['category']}")

        if product["original_price"] and product["original_currency"]:
            print(
                f"Original price: "
                f"{product['original_price']} "
                f"{product['original_currency']}"
            )
        else:
            print("Original price: Not listed")

        print(f"Match score: {product['match_score']}%")
        print("Reasons: " + "; ".join(product["reasons"]))

        if product["purchase_url"]:
            print(f"Purchase link: {product['purchase_url']}")

    print("\n" + "=" * 50)
