import os
import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, confusion_matrix, silhouette_score
)

# Output directories
IMAGES_DIR = "static/images"
MODELS_DIR = "models"
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Visual styling
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    'figure.facecolor': '#1e1e2f',
    'axes.facecolor': '#1e1e2f',
    'text.color': '#ffffff',
    'axes.labelcolor': '#ffffff',
    'xtick.color': '#ffffff',
    'ytick.color': '#ffffff',
    'font.family': 'sans-serif'
})

def run_eda(df):
    print("Generating Exploratory Data Analysis (EDA) plots...")
    
    # 1. Dataset summary
    print("\nDataset Summary:")
    print(df.describe())
    
    # 2. Correlation heatmap
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    # Drop scaled columns for a cleaner heatmap
    cols_to_corr = [c for c in numeric_df.columns if not c.endswith('_Scaled')]
    sns.heatmap(df[cols_to_corr].corr(), annot=True, cmap="coolwarm", fmt=".2f", cbar=True)
    plt.title("Correlation Heatmap", color='white', fontsize=16, pad=15)
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_correlation_heatmap.png", facecolor='#1e1e2f')
    plt.close()
    
    # 3. Customer age distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Age'], kde=True, color='#6c5ce7', bins=20)
    plt.title("Customer Age Distribution", color='white', fontsize=14, pad=10)
    plt.xlabel("Age", color='white')
    plt.ylabel("Count", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_age_distribution.png", facecolor='#1e1e2f')
    plt.close()
    
    # 4. Income distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Annual_Income'], kde=True, color='#00cec9', bins=20)
    plt.title("Annual Income Distribution", color='white', fontsize=14, pad=10)
    plt.xlabel("Annual Income ($)", color='white')
    plt.ylabel("Count", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_income_distribution.png", facecolor='#1e1e2f')
    plt.close()
    
    # 5. Purchase amount distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Purchase_Amount'], kde=True, color='#ff7675', bins=20)
    plt.title("Purchase Amount Distribution", color='white', fontsize=14, pad=10)
    plt.xlabel("Purchase Amount ($)", color='white')
    plt.ylabel("Count", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_purchase_amount_distribution.png", facecolor='#1e1e2f')
    plt.close()
    
    # 6. Spending score distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Spending_Score'], kde=True, color='#fdcb6e', bins=20)
    plt.title("Spending Score Distribution", color='white', fontsize=14, pad=10)
    plt.xlabel("Spending Score (1-100)", color='white')
    plt.ylabel("Count", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_spending_score_distribution.png", facecolor='#1e1e2f')
    plt.close()
    
    # 7. Product category distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(x='Product_Category', data=df, palette='viridis', hue='Product_Category', legend=False)
    plt.title("Product Category Distribution", color='white', fontsize=14, pad=10)
    plt.xlabel("Product Category", color='white')
    plt.ylabel("Number of Purchases", color='white')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_category_distribution.png", facecolor='#1e1e2f')
    plt.close()
    
    # 8. Monthly sales trend (using Purchase_Date)
    df['Purchase_Month'] = pd.to_datetime(df['Purchase_Date']).dt.to_period('M')
    monthly_sales = df.groupby('Purchase_Month')['Purchase_Amount'].sum().reset_index()
    monthly_sales['Purchase_Month'] = monthly_sales['Purchase_Month'].astype(str)
    
    plt.figure(figsize=(10, 5))
    sns.lineplot(x='Purchase_Month', y='Purchase_Amount', data=monthly_sales, marker='o', linewidth=2.5, color='#a29bfe')
    plt.title("Monthly Sales Trend", color='white', fontsize=14, pad=10)
    plt.xlabel("Month", color='white')
    plt.ylabel("Total Sales ($)", color='white')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_monthly_sales_trend.png", facecolor='#1e1e2f')
    plt.close()
    
    # 9. Revenue analysis by category
    category_revenue = df.groupby('Product_Category')['Purchase_Amount'].sum().reset_index()
    plt.figure(figsize=(8, 6))
    colors = ['#ff7675', '#74b9ff', '#55efc4', '#ffeaa7', '#a29bfe']
    plt.pie(category_revenue['Purchase_Amount'], labels=category_revenue['Product_Category'], autopct='%1.1f%%', colors=colors, textprops={'color':"w"})
    plt.title("Revenue Contribution by Category", color='white', fontsize=14, pad=10)
    plt.savefig(f"{IMAGES_DIR}/eda_revenue_analysis.png", facecolor='#1e1e2f')
    plt.close()
    
    # 10. Top-selling products
    plt.figure(figsize=(8, 5))
    top_products = df['Product_Name'].value_counts().head(8)
    sns.barplot(x=top_products.values, y=top_products.index, palette='magma', hue=top_products.index, legend=False)
    plt.title("Top-Selling Products (by purchase count)", color='white', fontsize=14, pad=10)
    plt.xlabel("Count", color='white')
    plt.ylabel("Product Name", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_top_products.png", facecolor='#1e1e2f')
    plt.close()
    
    # 11. Customer demographics (gender ratio)
    plt.figure(figsize=(6, 6))
    gender_counts = df['Gender'].value_counts()
    plt.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', colors=['#0984e3', '#e84393'], textprops={'color':"w"})
    plt.title("Customer Gender Ratio", color='white', fontsize=14, pad=10)
    plt.savefig(f"{IMAGES_DIR}/eda_gender_demographics.png", facecolor='#1e1e2f')
    plt.close()
    
    # 12. Purchase behavior (Income vs Spending Score)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='Annual_Income', y='Spending_Score', hue='Product_Category', data=df, palette='Set2')
    plt.title("Annual Income vs Spending Score", color='white', fontsize=14, pad=10)
    plt.xlabel("Annual Income ($)", color='white')
    plt.ylabel("Spending Score (1-100)", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/eda_income_vs_spending.png", facecolor='#1e1e2f')
    plt.close()
    
    print("EDA plots successfully generated and saved.")


def train_eval_models():
    # Load dataset
    df = pd.read_csv("data/cleaned_ecommerce_customers.csv")
    
    # Set features list (matching the Customer Analysis inputs)
    feature_cols = ['Age', 'Gender_Encoded', 'Annual_Income', 'Product_Category_Encoded', 'Total_Orders', 'Average_Rating', 'Last_Purchase_Days']
    
    # Extract scaler
    scaler = joblib.load("models/scaler.joblib")
    
    # X and Y definitions
    X = df[feature_cols]
    X_scaled = scaler.transform(X) # Standardize features
    
    # Split datasets for supervised learning
    X_train, X_test, y_train_purchase_amt, y_test_purchase_amt = train_test_split(X_scaled, df['Purchase_Amount'], test_size=0.2, random_state=42)
    _, _, y_train_purchased, y_test_purchased = train_test_split(X_scaled, df['Purchased'], test_size=0.2, random_state=42)
    _, _, y_train_churn, y_test_churn = train_test_split(X_scaled, df['Churn'], test_size=0.2, random_state=42)
    
    model_comparison = {}
    
    # ==========================================
    # 1. Linear Regression (Purchase Amount)
    # ==========================================
    print("\nTraining Linear Regression model...")
    t0 = time.time()
    lr = LinearRegression()
    lr.fit(X_train, y_train_purchase_amt)
    t_train = time.time() - t0
    
    y_pred_lr = lr.predict(X_test)
    mae = mean_absolute_error(y_test_purchase_amt, y_pred_lr)
    mse = mean_squared_error(y_test_purchase_amt, y_pred_lr)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_purchase_amt, y_pred_lr)
    
    # Save plot Actual vs Predicted
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test_purchase_amt, y_pred_lr, alpha=0.6, color='#0984e3')
    plt.plot([y_test_purchase_amt.min(), y_test_purchase_amt.max()], 
             [y_test_purchase_amt.min(), y_test_purchase_amt.max()], 
             'r--', lw=2)
    plt.title("Linear Regression: Actual vs Predicted Purchase Amount", color='white')
    plt.xlabel("Actual Purchase Amount ($)", color='white')
    plt.ylabel("Predicted Purchase Amount ($)", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/linear_regression_actual_vs_predicted.png", facecolor='#1e1e2f')
    plt.close()
    
    joblib.dump(lr, f"{MODELS_DIR}/linear_regression.joblib")
    print(f"LR Metrics - R2: {r2:.4f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    
    model_comparison['Linear Regression'] = {
        'Task': 'Predict Purchase Amount',
        'Accuracy': 'N/A',
        'Precision': 'N/A',
        'Recall': 'N/A',
        'F1 Score': 'N/A',
        'R2 Score': round(r2, 4),
        'MAE': round(mae, 2),
        'RMSE': round(rmse, 2),
        'Training Time (s)': round(t_train, 4)
    }

    # ==========================================
    # 2. Logistic Regression (Purchased prediction)
    # ==========================================
    print("\nTraining Logistic Regression model...")
    t0 = time.time()
    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(X_train, y_train_purchased)
    t_train = time.time() - t0
    
    y_pred_logreg = logreg.predict(X_test)
    y_prob_logreg = logreg.predict_proba(X_test)[:, 1]
    
    acc_log = accuracy_score(y_test_purchased, y_pred_logreg)
    prec_log = precision_score(y_test_purchased, y_pred_logreg)
    rec_log = recall_score(y_test_purchased, y_pred_logreg)
    f1_log = f1_score(y_test_purchased, y_pred_logreg)
    
    # Save Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test_purchased, y_pred_logreg)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    plt.title("Logistic Regression Confusion Matrix", color='white')
    plt.xlabel("Predicted", color='white')
    plt.ylabel("Actual", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/logistic_regression_conf_matrix.png", facecolor='#1e1e2f')
    plt.close()
    
    # Save ROC Curve
    fpr, tpr, _ = roc_curve(y_test_purchased, y_prob_logreg)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='#00cec9', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--')
    plt.title("Logistic Regression ROC Curve", color='white')
    plt.xlabel("False Positive Rate", color='white')
    plt.ylabel("True Positive Rate", color='white')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/logistic_regression_roc_curve.png", facecolor='#1e1e2f')
    plt.close()
    
    joblib.dump(logreg, f"{MODELS_DIR}/logistic_regression.joblib")
    print(f"LogReg Metrics - Accuracy: {acc_log:.4f}, Precision: {prec_log:.4f}, Recall: {rec_log:.4f}, F1: {f1_log:.4f}")
    
    model_comparison['Logistic Regression'] = {
        'Task': 'Predict Purchase (0/1)',
        'Accuracy': round(acc_log, 4),
        'Precision': round(prec_log, 4),
        'Recall': round(rec_log, 4),
        'F1 Score': round(f1_log, 4),
        'R2 Score': 'N/A',
        'AUC': round(roc_auc, 2),
        'Training Time (s)': round(t_train, 4)
    }

    # ==========================================
    # 3. Decision Tree (Purchase Behavior)
    # ==========================================
    print("\nTraining Decision Tree model...")
    t0 = time.time()
    dt = DecisionTreeClassifier(max_depth=4, random_state=42) # depth limit for visualization
    dt.fit(X_train, y_train_purchased)
    t_train = time.time() - t0
    
    y_pred_dt = dt.predict(X_test)
    acc_dt = accuracy_score(y_test_purchased, y_pred_dt)
    prec_dt = precision_score(y_test_purchased, y_pred_dt)
    rec_dt = recall_score(y_test_purchased, y_pred_dt)
    f1_dt = f1_score(y_test_purchased, y_pred_dt)
    
    # Save Decision Tree Visualization
    plt.figure(figsize=(15, 8))
    plot_tree(dt, feature_names=feature_cols, class_names=['No Purchase', 'Purchase'], 
              filled=True, rounded=True, fontsize=10)
    plt.title("Decision Tree Path Analysis (Depth=4)", color='white', fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/decision_tree_visualization.png", facecolor='#1e1e2f')
    plt.close()
    
    # Feature Importance Plot
    plt.figure(figsize=(8, 5))
    dt_importances = pd.Series(dt.feature_importances_, index=feature_cols).sort_values(ascending=True)
    dt_importances.plot(kind='barh', color='#ffeaa7')
    plt.title("Decision Tree Feature Importance", color='white')
    plt.xlabel("Importance Score", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/decision_tree_feature_importance.png", facecolor='#1e1e2f')
    plt.close()
    
    joblib.dump(dt, f"{MODELS_DIR}/decision_tree.joblib")
    
    model_comparison['Decision Tree'] = {
        'Task': 'Analyze Purchase Behavior',
        'Accuracy': round(acc_dt, 4),
        'Precision': round(prec_dt, 4),
        'Recall': round(rec_dt, 4),
        'F1 Score': round(f1_dt, 4),
        'R2 Score': 'N/A',
        'Training Time (s)': round(t_train, 4)
    }

    # ==========================================
    # 4. Random Forest (Churn Prediction)
    # ==========================================
    print("\nTraining Random Forest model...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train, y_train_churn)
    t_train = time.time() - t0
    
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test_churn, y_pred_rf)
    prec_rf = precision_score(y_test_churn, y_pred_rf)
    rec_rf = recall_score(y_test_churn, y_pred_rf)
    f1_rf = f1_score(y_test_churn, y_pred_rf)
    
    # Feature Importance Plot
    plt.figure(figsize=(8, 5))
    rf_importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)
    rf_importances.plot(kind='barh', color='#e84393')
    plt.title("Random Forest Feature Importance (Churn Prediction)", color='white')
    plt.xlabel("Importance Score", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/random_forest_feature_importance.png", facecolor='#1e1e2f')
    plt.close()
    
    joblib.dump(rf, f"{MODELS_DIR}/random_forest.joblib")
    print(f"RF Churn Metrics - Accuracy: {acc_rf:.4f}, F1: {f1_rf:.4f}")
    
    model_comparison['Random Forest'] = {
        'Task': 'Predict Customer Churn',
        'Accuracy': round(acc_rf, 4),
        'Precision': round(prec_rf, 4),
        'Recall': round(rec_rf, 4),
        'F1 Score': round(f1_rf, 4),
        'R2 Score': 'N/A',
        'Training Time (s)': round(t_train, 4)
    }

    # ==========================================
    # 5. K-Means Clustering (Customer Segmentation)
    # ==========================================
    print("\nRunning K-Means Clustering...")
    # Silhouette & Elbow evaluation
    sse = []
    k_range = range(1, 11)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        sse.append(km.inertia_)
        
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, sse, marker='o', color='#55efc4', linewidth=2)
    plt.title("Elbow Method for Optimal K", color='white')
    plt.xlabel("Number of Clusters (K)", color='white')
    plt.ylabel("SSE (Inertia)", color='white')
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/kmeans_elbow.png", facecolor='#1e1e2f')
    plt.close()
    
    # Choose K=4 for the clusters (Premium, Regular, Budget, Inactive)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, cluster_labels)
    
    print(f"K-Means Silhouette Score for K=4: {sil_score:.4f}")
    
    df['Cluster'] = cluster_labels
    
    # Calculate profiles of each cluster to label them logically
    # Cluster Labels mapping
    cluster_profiles = df.groupby('Cluster')[['Annual_Income', 'Total_Orders', 'Last_Purchase_Days', 'Spending_Score']].mean()
    print("Cluster centroids average values:")
    print(cluster_profiles)
    
    # Logical naming algorithm:
    # 1. Inactive: Highest average Last_Purchase_Days
    inactive_cluster = cluster_profiles['Last_Purchase_Days'].idxmax()
    
    # Exclude inactive for others
    remaining_clusters = [c for c in range(4) if c != inactive_cluster]
    remaining_profiles = cluster_profiles.loc[remaining_clusters]
    
    # 2. Premium: Highest Annual Income among remaining
    premium_cluster = remaining_profiles['Annual_Income'].idxmax()
    
    remaining_clusters = [c for c in remaining_clusters if c != premium_cluster]
    remaining_profiles = cluster_profiles.loc[remaining_clusters]
    
    # 3. Budget: Lowest Annual Income but high/medium orders
    budget_cluster = remaining_profiles['Annual_Income'].idxmin()
    
    # 4. Regular: The remaining one
    regular_cluster = [c for c in remaining_clusters if c != budget_cluster][0]
    
    cluster_name_mapping = {
        inactive_cluster: "Inactive",
        premium_cluster: "Premium",
        budget_cluster: "Budget",
        regular_cluster: "Regular"
    }
    
    df['Customer_Segment'] = df['Cluster'].map(cluster_name_mapping)
    print("Derived Cluster Name Mapping:")
    print(cluster_name_mapping)
    
    # Save the cluster model and label mapping together
    kmeans_pack = {
        'model': kmeans,
        'mapping': cluster_name_mapping
    }
    joblib.dump(kmeans_pack, f"{MODELS_DIR}/kmeans.joblib")
    
    # Save Silhouette score for reports
    model_comparison['K-Means Clustering'] = {
        'Task': 'Customer Segmentation',
        'Accuracy': 'N/A',
        'Precision': 'N/A',
        'Recall': 'N/A',
        'F1 Score': 'N/A',
        'R2 Score': 'N/A',
        'Silhouette Score': round(sil_score, 4),
        'Training Time (s)': 0.05 # Approximate
    }

    # ==========================================
    # 6. PCA (Dimensionality Reduction)
    # ==========================================
    print("\nRunning PCA reduction...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained_variance = pca.explained_variance_ratio_
    
    print(f"PCA Explained Variance: {explained_variance[0]:.4f}, {explained_variance[1]:.4f} (Total: {explained_variance.sum():.4f})")
    
    df['PCA1'] = X_pca[:, 0]
    df['PCA2'] = X_pca[:, 1]
    
    # Plot customer clusters in PCA space
    plt.figure(figsize=(9, 7))
    sns.scatterplot(x='PCA1', y='PCA2', hue='Customer_Segment', data=df, palette='Set1', s=60, alpha=0.8)
    plt.title(f"Customer Clusters in 2D PCA Space (Var explained: {explained_variance.sum()*100:.1f}%)", color='white', fontsize=14)
    plt.xlabel(f"PC1 ({explained_variance[0]*100:.1f}%)", color='white')
    plt.ylabel(f"PC2 ({explained_variance[1]*100:.1f}%)", color='white')
    plt.legend(title="Segment")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/pca_clusters.png", facecolor='#1e1e2f')
    plt.close()
    
    plt.figure(figsize=(9, 7))
    sns.scatterplot(x='PCA1', y='PCA2', hue='Customer_Segment', data=df, palette='Set1', s=60, alpha=0.8)
    plt.title("K-Means Customer Segmentation Visualization", color='white', fontsize=14)
    plt.xlabel("PCA Component 1", color='white')
    plt.ylabel("PCA Component 2", color='white')
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/kmeans_clusters.png", facecolor='#1e1e2f')
    plt.close()

    # Save PCA model
    joblib.dump(pca, f"{MODELS_DIR}/pca.joblib")
    
    # Save the updated dataframe with segments to CSV
    df.to_csv("data/cleaned_ecommerce_customers.csv", index=False)
    print("Cleaned CSV updated with Customer_Segment and PCA coordinates.")

    # ==========================================
    # 7. KNN Recommendation Engine
    # ==========================================
    print("\nSetting up KNN Recommendation Engine...")
    # KNN should find similar customers in the scaled feature space
    knn = NearestNeighbors(n_neighbors=6, metric='euclidean') # 6 neighbors because the first one is the customer itself
    knn.fit(X_scaled)
    joblib.dump(knn, f"{MODELS_DIR}/knn_recommendation.joblib")
    print("KNN model saved successfully.")
    
    # Save comparison table
    with open(f"{MODELS_DIR}/model_comparison.json", "w") as f:
        json.dump(model_comparison, f, indent=4)
    print("Model comparison metrics saved to models/model_comparison.json.")


if __name__ == "__main__":
    # Load or preprocess data
    if not os.path.exists("data/cleaned_ecommerce_customers.csv"):
        from preprocessing import preprocess_dataset
        df = preprocess_dataset()
    else:
        df = pd.read_csv("data/cleaned_ecommerce_customers.csv")
        
    run_eda(df)
    train_eval_models()
    print("\nAll models trained, evaluated, and saved successfully!")
