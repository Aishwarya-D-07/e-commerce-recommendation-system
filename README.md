# E-Commerce Customer Intelligence Platform (CustomerIQ)

A complete production-quality, modular, and beginner-friendly AI-powered customer intelligence platform built using Python, Flask, SQLite, Pandas, NumPy, Scikit-learn, and Chart.js. 

This platform predicts consumer spending amounts, purchase propensity scores, and customer churn risks. It also automates customer cohort segmentation and outputs next-best-product recommendations using K-Nearest Neighbors (KNN).

---

## 🌟 Key Features

* **Interactive Executive Dashboard**: Track real-time sales KPIs (Total Revenue, Active Shoppers, Ticket Size, Churn Rates, Orders) and visualize trends dynamically via Chart.js.
* **Customer Profiler API**: A combined prediction pipeline where entering age, gender, income, category, and historical orders yields:
  * **Estimated Spending** (Linear Regression)
  * **Purchase Likelihood** (Logistic Regression)
  * **Customer Segment Cohort** (K-Means Clustering)
  * **Churn Probability** (Random Forest Classifier)
  * **Top 5 Product Recommendations** (KNN Neighbor Profiler)
* **Similarity-Based Recommender**: Search for an existing customer in the database to see their 5 mathematically nearest neighbor consumer profiles, similarity scores, and aggregated products recommendations.
* **Analytical Reports Hub**: Inspect performance matrices, training times, ROC curves, confusion matrices, feature importance graphs, and decision trees.
* **Data Exporters**: Download session prediction history to CSV or print analytical layouts directly to PDF.
* **Sleek Glassmorphism Interface**: Responsive custom design with a dark mode glow, micro-animations, and clean layout cards.

---

## 📂 Project Structure

```text
d:\ML project/
├── data/                       # Dataset store
│   ├── ecommerce_customers.csv # Synthetic raw database
│   └── ecommerce.db            # Active SQLite database
├── models/                     # joblib binary files & encoders
│   ├── linear_regression.joblib
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── kmeans.joblib
│   ├── pca.joblib
│   ├── knn_recommendation.joblib
│   ├── scaler.joblib
│   ├── gender_encoder.joblib
│   ├── category_encoder.joblib
│   └── model_comparison.json
├── src/                        # Machine Learning Pipeline modules
│   ├── data_generator.py       # Realistic synthetic data builder
│   ├── preprocessing.py        # Outlier handling & feature scaling
│   ├── train_models.py         # Training, evaluations & plots output
│   └── db_helper.py            # SQLite helper and KPI queries
├── static/                     # CSS, JS and generated EDA plots
│   ├── css/
│   │   └── style.css           # Dark theme styling & animations
│   ├── js/
│   │   ├── main.js             # AJAX forms & exports
│   │   └── charts.js           # Dynamic Chart.js controllers
│   └── images/                 # Matplotlib output graphs
├── templates/                  # Jinja2 layouts
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── analysis.html
│   ├── recommendation.html
│   ├── reports.html
│   └── about.html
├── app.py                      # Flask Server entrypoint
├── requirements.txt            # Dependency configuration
└── README.md                   # System documentation
```

---

## 🛠️ Installation & Setup

### 1. Prerequisite: Python Environment
Make sure Python 3.8+ is installed on your local machine.

### 2. Clone/Prepare the Directory
Open your terminal in the workspace directory `d:\ML project`.

### 3. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows powershell:
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate
```

### 4. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 5. Generate Data and Train Models
Run the training module runner. This generates the 1,000 customer synthetic dataset, handles pre-processing, fits the scaler/encoders, runs all 7 ML pipelines, saves the serialized binary artifacts, and exports 15+ evaluation/EDA charts to `static/images/`.
```bash
python src/train_models.py
```

### 6. Run the Flask Web Application
```bash
python app.py
```
Open your browser and navigate to: **[http://localhost:5000](http://localhost:5000)**

---

## 📊 Under the Hood: Machine Learning Pipelines

1. **Linear Regression (Spending prediction)**: Estimates purchase checkouts based on historical transactions, age, and annual incomes.
2. **Logistic Regression (Propensity scoring)**: Outputs binary probability (0 or 1) representing whether a session will lead to checkouts.
3. **Decision Tree (Behavior mapping)**: Plots feature boundaries and decision paths (max depth = 4) explaining category shopping behaviors.
4. **Random Forest (Churn guard)**: Runs on client engagement metrics to estimate retention risks.
5. **K-Means Clustering (Segmentation)**: Automatically identifies 4 core cohorts:
   * **Premium**: High-income power shoppers buying expensive items frequently.
   * **Regular**: Balanced income and purchase values.
   * **Budget**: Low-income shoppers with high transaction frequencies.
   * **Inactive**: Dormant shoppers with long elapsed intervals.
6. **PCA (Dimensionality reduction)**: Projects the 7-dimensional standardized dataset features to 2D space for plotting customer boundaries.
7. **KNN Engine (Product recommendations)**: Uses Euclidean distance metrics to locate target buyers, aggregates neighbor items, and ranks them by popularity to recommend top matching products.

---

## 🔒 Security & Public Deployment Guide

This application has been hardened for public production hosting. Standard configuration and security options are handled via environment variables (which can be loaded from a `.env` file).

### 1. Environment Variables

Create a `.env` file in the root directory (using `.env.example` as a template):
```ini
# Flask configuration
SECRET_KEY=your-random-production-secret-key-here
FLASK_DEBUG=False
PORT=5000
ENV=production
```

### 2. Deploying to Render (Recommended)

1. Create an account on **[Render](https://render.com/)**.
2. Push your project folder to a Git repository (e.g., GitHub or GitLab) and link it to Render.
3. Render will automatically detect the [render.yaml](file:///d:/ML project/render.yaml) blueprint file. Simply click **Deploy** in the Render dashboard.
4. If setting up manually, create a **Web Service** on Render with these settings:
   - **Environment**: `Python`
   - **Build Command**: `pip install -r requirements.txt && python src/train_models.py`
   - **Start Command**: `gunicorn wsgi:app`
   - Add environment variables:
     - `FLASK_DEBUG`: `False`
     - `SECRET_KEY`: (generate a secure random string)
     - `PORT`: `5000`

### 3. Deploying via Docker (Fly.io, AWS, DigitalOcean, GCP)

The workspace includes a production-ready [Dockerfile](file:///d:/ML project/Dockerfile). To build and run the container locally or on a cloud container host:
```bash
# Build the Docker image (this will automatically initialize data and train the ML models)
docker build -t customeriq .

# Run the container
docker run -p 5000:5000 --env-file .env customeriq
```

### 4. Running with Production Server locally (Windows/Waitress)
If you want to run the production server locally on Windows:
1. Set the environment variable `ENV` to `production` (in `.env` or system environment).
2. Execute `python app.py`. This will load Waitress instead of Flask's debug server:
   ```bash
   Starting Waitress production server on 0.0.0.0:5000...
   ```
