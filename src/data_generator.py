import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_synthetic_data(num_records=1000, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    # Lists for synthetic names
    first_names = [
        "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda", "William", "Elizabeth",
        "David", "Barbara", "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah", "Charles", "Karen",
        "Christopher", "Nancy", "Daniel", "Lisa", "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra",
        "Donald", "Ashley", "Steven", "Dorothy", "Paul", "Kimberly", "Andrew", "Emily", "Joshua", "Donna",
        "Kenneth", "Michelle", "Kevin", "Carol", "Brian", "Amanda", "George", "Melissa", "Timothy", "Deborah"
    ]
    last_names = [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
        "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
        "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson",
        "Walker", "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores",
        "Green", "Adams", "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell", "Carter", "Roberts"
    ]

    categories = ["Electronics", "Clothing", "Home & Kitchen", "Beauty", "Sports & Outdoors"]
    products_map = {
        "Electronics": ["Smartphone", "Wireless Headphones", "Smartwatch", "Laptop", "Bluetooth Speaker", "Tablet"],
        "Clothing": ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Sweater", "Dress"],
        "Home & Kitchen": ["Coffee Maker", "Air Fryer", "Blender", "Vacuum Cleaner", "Dinnerware Set", "Desk Lamp"],
        "Beauty": ["Moisturizer", "Perfume", "Lipstick Set", "Face Serum", "Hair Dryer", "Eye Palette"],
        "Sports & Outdoors": ["Yoga Mat", "Dumbbells Set", "Water Bottle", "Running Shoes", "Backpack", "Camping Tent"]
    }

    genders = ["Male", "Female"]

    data = []
    
    # Generate dates over the last year
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)

    for i in range(1, num_records + 1):
        cust_id = f"CUST{i:04d}"
        name = f"{random.choice(first_names)} {random.choice(last_names)}"
        age = int(np.random.normal(38, 12))  # Mean age 38, std dev 12
        age = max(18, min(75, age))  # Clip between 18 and 75
        gender = random.choice(genders)
        
        # Annual Income related to age (peak in middle age)
        base_income = 40000 + (age - 18) * 1500 if age < 45 else 80000 - (age - 45) * 1000
        income = int(np.random.normal(base_income, 15000))
        income = max(15000, min(180000, income))
        
        # Spending score between 1 and 100 (some random, some related to income)
        # We will create groups: Premium (high income, high spending), Budget (low income, high spending), 
        # Regular (moderate income, moderate spending), Inactive (low/moderate income, low spending)
        rand_val = random.random()
        if rand_val < 0.2:  # Premium potential
            income = int(np.random.uniform(90000, 160000))
            spending_score = int(np.random.uniform(70, 99))
        elif rand_val < 0.4:  # Budget shoppers
            income = int(np.random.uniform(20000, 50000))
            spending_score = int(np.random.uniform(60, 95))
        elif rand_val < 0.7:  # Regular
            income = int(np.random.uniform(50000, 90000))
            spending_score = int(np.random.uniform(35, 70))
        else:  # Inactive or low spenders
            spending_score = int(np.random.uniform(5, 35))
            
        spending_score = max(1, min(100, spending_score))
        
        # Select product category and name
        category = random.choice(categories)
        product = random.choice(products_map[category])
        
        # Purchase amount is highly correlated with Annual Income and Spending Score
        base_purchase = (income * 0.001) + (spending_score * 3.5)
        purchase_amount = np.random.normal(base_purchase, base_purchase * 0.25)
        purchase_amount = round(max(10.0, purchase_amount), 2)
        
        # Total orders: related to spending score
        total_orders = int(np.random.poisson(lam=(spending_score / 8) + 2))
        total_orders = max(1, min(60, total_orders))
        
        # Average Rating
        avg_rating = round(np.random.normal(4.1, 0.6), 1)
        avg_rating = max(1.0, min(5.0, avg_rating))
        
        # Last purchase days: high spending score usually implies recent purchase
        lambda_days = max(5, 120 - spending_score)
        last_purchase_days = int(np.random.exponential(scale=lambda_days))
        last_purchase_days = max(1, min(365, last_purchase_days))
        
        # Purchased (binary flag: 1 if customer purchased in recent session, e.g. based on spending score and rating)
        prob_purchased = (spending_score / 150) + (avg_rating / 10)
        prob_purchased = max(0.05, min(0.95, prob_purchased))
        purchased = 1 if random.random() < prob_purchased else 0
        
        # Generate a random purchase date in the last year based on last_purchase_days
        purchase_date = end_date - timedelta(days=last_purchase_days)
        purchase_date_str = purchase_date.strftime("%Y-%m-%d")
        
        data.append({
            "Customer_ID": cust_id,
            "Customer_Name": name,
            "Age": age,
            "Gender": gender,
            "Annual_Income": income,
            "Product_Category": category,
            "Purchase_Amount": purchase_amount,
            "Purchased": purchased,
            "Total_Orders": total_orders,
            "Average_Rating": avg_rating,
            "Last_Purchase_Days": last_purchase_days,
            "Spending_Score": spending_score,
            "Product_Name": product,
            "Purchase_Date": purchase_date_str
        })
        
    df = pd.DataFrame(data)
    
    # Ensure data folder exists
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/ecommerce_customers.csv", index=False)
    print(f"Generated {num_records} synthetic records and saved to data/ecommerce_customers.csv")
    return df

if __name__ == "__main__":
    generate_synthetic_data()
