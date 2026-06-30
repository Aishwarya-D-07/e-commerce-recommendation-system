import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file, make_response
import io
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ensure the root directory is on the path so we can import src
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src import db_helper

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', os.urandom(24).hex())

# Security Headers Middleware
@app.after_request
def add_security_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'SAMEORIGIN'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
        "font-src 'self' https://cdnjs.cloudflare.com https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self';"
    )
    return response


# Global variables for models and utilities
MODELS = {}
ENCODERS = {}
SCALER = None
MODEL_COMPARISON = {}
CUSTOMER_IDS = []

def load_ml_assets():
    global SCALER, MODEL_COMPARISON, CUSTOMER_IDS
    print("Loading Machine Learning assets...")
    try:
        # Load scaler
        SCALER = joblib.load("models/scaler.joblib")
        
        # Load encoders
        ENCODERS['Gender'] = joblib.load("models/gender_encoder.joblib")
        ENCODERS['Product_Category'] = joblib.load("models/category_encoder.joblib")
        
        # Load models
        MODELS['linear_regression'] = joblib.load("models/linear_regression.joblib")
        MODELS['logistic_regression'] = joblib.load("models/logistic_regression.joblib")
        MODELS['decision_tree'] = joblib.load("models/decision_tree.joblib")
        MODELS['random_forest'] = joblib.load("models/random_forest.joblib")
        MODELS['kmeans'] = joblib.load("models/kmeans.joblib")
        MODELS['pca'] = joblib.load("models/pca.joblib")
        MODELS['knn'] = joblib.load("models/knn_recommendation.joblib")
        
        # Load comparison summary
        if os.path.exists("models/model_comparison.json"):
            with open("models/model_comparison.json", "r") as f:
                MODEL_COMPARISON = json.load(f)
                
        # Load Customer ID list from cleaned dataset for index mapping in KNN
        if os.path.exists("data/cleaned_ecommerce_customers.csv"):
            df_clean = pd.read_csv("data/cleaned_ecommerce_customers.csv")
            CUSTOMER_IDS = df_clean['Customer_ID'].tolist()
            
        print("All ML models and preprocessors loaded successfully!")
    except Exception as e:
        print(f"Error loading ML assets: {e}")
        print("Please ensure that 'src/train_models.py' has been run to train and serialize the models first.")

# ==========================================
# UI Page Routes
# ==========================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    kpis = db_helper.get_kpis()
    categories = db_helper.get_all_categories()
    return render_template('dashboard.html', kpis=kpis, categories=categories)

@app.route('/analysis')
def analysis():
    categories = db_helper.get_all_categories()
    return render_template('analysis.html', categories=categories)

@app.route('/recommendation')
def recommendation():
    categories = db_helper.get_all_categories()
    return render_template('recommendation.html', categories=categories)

@app.route('/reports')
def reports():
    return render_template('reports.html', metrics=MODEL_COMPARISON)

@app.route('/about')
def about():
    return render_template('about.html')

# ==========================================
# API Routes for Predictions and Actions
# ==========================================

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if not SCALER:
        return jsonify({"error": "ML models are not loaded. Train the models first."}), 500
        
    try:
        data = request.json
        
        # Extract inputs from request
        age = float(data.get('age', 35))
        gender = data.get('gender', 'Male')
        income = float(data.get('annual_income', 50000))
        category = data.get('product_category', 'Electronics')
        total_orders = float(data.get('total_orders', 5))
        avg_rating = float(data.get('average_rating', 4.0))
        last_purchase_days = float(data.get('last_purchase_days', 30))
        
        # 1. Encode categorical inputs
        try:
            gender_encoded = int(ENCODERS['Gender'].transform([gender])[0])
        except Exception:
            gender_encoded = 0 if gender == "Male" else 1
            
        try:
            category_encoded = int(ENCODERS['Product_Category'].transform([category])[0])
        except Exception:
            category_encoded = 0 # Default fallback
            
        # 2. Scale features
        # Features order must match exactly with model training:
        # ['Age', 'Gender_Encoded', 'Annual_Income', 'Product_Category_Encoded', 'Total_Orders', 'Average_Rating', 'Last_Purchase_Days']
        features = np.array([[
            age, 
            gender_encoded, 
            income, 
            category_encoded, 
            total_orders, 
            avg_rating, 
            last_purchase_days
        ]])
        
        features_scaled = SCALER.transform(features)
        
        # 3. Model Predictions
        
        # Linear Regression: Spending (Purchase Amount)
        predicted_spending = float(MODELS['linear_regression'].predict(features_scaled)[0])
        predicted_spending = round(max(0.0, predicted_spending), 2)
        
        # Logistic Regression: Purchase Probability
        purchase_prob = float(MODELS['logistic_regression'].predict_proba(features_scaled)[0][1])
        purchase_probability = round(purchase_prob * 100, 2)
        
        # Random Forest: Churn Risk
        churn_prob = float(MODELS['random_forest'].predict_proba(features_scaled)[0][1])
        churn_risk = round(churn_prob * 100, 2)
        
        # K-Means: Customer Segment
        cluster_id = int(MODELS['kmeans']['model'].predict(features_scaled)[0])
        customer_segment = MODELS['kmeans']['mapping'].get(cluster_id, "Regular")
        
        # KNN: Recommender (Finding Top 5 recommendations based on nearest neighbors)
        distances, indices = MODELS['knn'].kneighbors(features_scaled)
        
        # Find product names purchased by these neighbors
        neighbor_indices = indices[0]
        neighbor_ids = [CUSTOMER_IDS[idx] for idx in neighbor_indices if idx < len(CUSTOMER_IDS)]
        
        # Query products of these neighbors
        conn = db_helper.get_db_connection()
        placeholders = ','.join(['?'] * len(neighbor_ids))
        query = f"SELECT Product_Name, Product_Category, COUNT(*) as count, AVG(Purchase_Amount) as avg_price, AVG(Average_Rating) as avg_rating FROM customers WHERE Customer_ID IN ({placeholders}) GROUP BY Product_Name ORDER BY count DESC LIMIT 5"
        
        cursor = conn.cursor()
        cursor.execute(query, neighbor_ids)
        recommended_products_rows = cursor.fetchall()
        conn.close()
        
        recommended_products = []
        for i, row in enumerate(recommended_products_rows):
            # Calculate a recommendation score based on similarity (1/(1+distance)) of neighbors and product frequency
            dist = distances[0][min(i, len(distances[0])-1)]
            sim = 1 / (1 + dist)
            score = round(sim * 100 * (row['count'] / 5.0), 2)
            score = min(99.9, max(50.0, score)) # normalise to a neat indicator
            
            recommended_products.append({
                "Product_Name": row['Product_Name'],
                "Product_Category": row['Product_Category'],
                "Avg_Price": round(row['avg_price'], 2),
                "Rating": round(row['avg_rating'], 1),
                "Score": score
            })
            
        # If recommendations are dry, fallback to top selling products in category
        if len(recommended_products) < 5:
            top_selling = db_helper.get_top_selling_products(limit=5)
            for item in top_selling:
                if len(recommended_products) >= 5:
                    break
                # Deduplicate
                if not any(r['Product_Name'] == item['Product_Name'] for r in recommended_products):
                    recommended_products.append({
                        "Product_Name": item['Product_Name'],
                        "Product_Category": item['Product_Category'],
                        "Avg_Price": round(item['total_sales'] / item['units_sold'], 2),
                        "Rating": 4.2,
                        "Score": 65.0
                    })

        return jsonify({
            "predicted_spending": predicted_spending,
            "purchase_probability": purchase_probability,
            "customer_segment": customer_segment,
            "churn_risk": churn_risk,
            "recommendations": recommended_products
        })
        
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route('/api/search_customers', methods=['GET'])
def api_search():
    query = request.args.get('query', '')
    category = request.args.get('category', 'All')
    try:
        results = db_helper.search_customers(query, category)
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/customer_recommendations', methods=['GET'])
def api_cust_recs():
    customer_id = request.args.get('customer_id', '')
    if not customer_id:
        return jsonify({"error": "Customer ID required"}), 400
        
    if not SCALER:
        return jsonify({"error": "ML assets not initialized"}), 500
        
    try:
        cust = db_helper.get_customer_by_id(customer_id)
        if not cust:
            return jsonify({"error": f"Customer {customer_id} not found."}), 404
            
        # Predict recommendations using the KNN engine
        # 1. Scale customer features
        feature_cols = ['Age', 'Gender_Encoded', 'Annual_Income', 'Product_Category_Encoded', 'Total_Orders', 'Average_Rating', 'Last_Purchase_Days']
        features = np.array([[cust[col] for col in feature_cols]])
        features_scaled = SCALER.transform(features)
        
        # 2. Find nearest neighbors
        # We query for 6 neighbors because index 0 is likely the customer themselves
        distances, indices = MODELS['knn'].kneighbors(features_scaled)
        
        neighbor_indices = indices[0][1:]  # Exclude itself (index 0)
        neighbor_ids = [CUSTOMER_IDS[idx] for idx in neighbor_indices if idx < len(CUSTOMER_IDS)]
        
        # Query neighbors profiles
        conn = db_helper.get_db_connection()
        placeholders = ','.join(['?'] * len(neighbor_ids))
        cursor = conn.cursor()
        
        # Get details of similar customers
        cursor.execute(f"SELECT Customer_ID, Customer_Name, Age, Gender, Annual_Income, Spending_Score, Product_Category, Purchase_Amount FROM customers WHERE Customer_ID IN ({placeholders})", neighbor_ids)
        similar_customers_rows = cursor.fetchall()
        
        # Get recommended products
        query = f"""
            SELECT Product_Name, Product_Category, 
                   COUNT(*) as count, 
                   AVG(Purchase_Amount) as avg_price, 
                   AVG(Average_Rating) as avg_rating 
            FROM customers 
            WHERE Customer_ID IN ({placeholders}) 
            GROUP BY Product_Name 
            ORDER BY count DESC 
            LIMIT 5
        """
        cursor.execute(query, neighbor_ids)
        recommended_products_rows = cursor.fetchall()
        conn.close()
        
        # Structure neighbors
        similar_customers = []
        for i, row in enumerate(similar_customers_rows):
            dist = distances[0][i+1] # Match offset
            sim = 1 / (1 + dist)
            similar_customers.append({
                "Customer_ID": row['Customer_ID'],
                "Customer_Name": row['Customer_Name'],
                "Age": row['Age'],
                "Gender": row['Gender'],
                "Annual_Income": row['Annual_Income'],
                "Spending_Score": row['Spending_Score'],
                "Product_Category": row['Product_Category'],
                "Purchase_Amount": row['Purchase_Amount'],
                "Similarity_Score": round(sim * 100, 2)
            })
            
        similar_customers = sorted(similar_customers, key=lambda x: x['Similarity_Score'], reverse=True)
            
        # Structure recommended products
        recommended_products = []
        for i, row in enumerate(recommended_products_rows):
            dist = distances[0][i+1] if i+1 < len(distances[0]) else distances[0][-1]
            sim = 1 / (1 + dist)
            score = round(sim * 100 * (row['count'] / 4.0), 2)
            score = min(99.9, max(50.0, score))
            
            recommended_products.append({
                "Product_Name": row['Product_Name'],
                "Product_Category": row['Product_Category'],
                "Avg_Price": round(row['avg_price'], 2),
                "Rating": round(row['avg_rating'], 1),
                "Score": score
            })
            
        return jsonify({
            "target_customer": cust,
            "similar_customers": similar_customers,
            "recommendations": recommended_products
        })
        
    except Exception as e:
        return jsonify({"error": f"Failed to retrieve recommendations: {str(e)}"}), 500


@app.route('/api/dashboard_charts_data')
def dashboard_charts_data():
    try:
        monthly_sales = db_helper.get_monthly_sales()
        category_revenue = db_helper.get_category_revenue()
        top_products = db_helper.get_top_selling_products(limit=6)
        return jsonify({
            "monthly_sales": monthly_sales,
            "category_revenue": category_revenue,
            "top_products": top_products
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/export_predictions_csv', methods=['POST'])
def export_predictions_csv():
    try:
        data = request.json
        predictions = data.get('predictions', [])
        
        if not predictions:
            return jsonify({"error": "No predictions to export"}), 400
            
        df = pd.DataFrame(predictions)
        
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        response = make_response(output.getvalue())
        response.headers["Content-Disposition"] = "attachment; filename=customer_predictions.csv"
        response.headers["Content-type"] = "text/csv"
        return response
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Initialize SQLite database if it doesn't exist
if not os.path.exists("data/ecommerce.db"):
    db_helper.init_database()
# Load ML assets
load_ml_assets()

if __name__ == '__main__':
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() in ('true', '1')
    
    if os.environ.get('ENV') == 'production':
        print(f"Starting Waitress production server on {host}:{port}...")
        from waitress import serve
        serve(app, host=host, port=port)
    else:
        print(f"Starting Flask development server on {host}:{port}...")
        app.run(debug=debug, host=host, port=port)

