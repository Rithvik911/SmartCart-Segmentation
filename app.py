import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from kneed import KneeLocator

st.set_page_config(page_title="SmartCart Segmentation", layout="wide")

st.title("SmartCart Customer Segmentation System")
st.markdown("Unsupervised ML system to segment customers into behaviour-based clusters using KMeans and Agglomerative Clustering.")

# ---- Load Data ----
@st.cache_data
def load_and_process():
    df = pd.read_csv("smartcart_customers.csv")

    # Handle missing values
    df["Income"] = df["Income"].fillna(df["Income"].median())

    # Feature Engineering
    df["Age"] = 2026 - df["Year_Birth"]
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    reference_date = df["Dt_Customer"].max()
    df["Customer_Tenure_Days"] = (reference_date - df["Dt_Customer"]).dt.days
    df["Total_Spending"] = (df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"]
                            + df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"])
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Education"] = df["Education"].replace({
        "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
        "Graduation": "Graduate",
        "Master": "Postgraduate", "PhD": "Postgraduate"
    })
    df["Living_With"] = df["Marital_Status"].replace({
        "Married": "Partner", "Together": "Partner",
        "Single": "Alone", "Divorced": "Alone",
        "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"
    })

    # Drop columns
    cols = ["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer"]
    spending_cols = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
    df_cleaned = df.drop(columns=cols + spending_cols)

    # Remove outliers
    df_cleaned = df_cleaned[(df_cleaned["Age"] < 90)]
    df_cleaned = df_cleaned[(df_cleaned["Income"] < 600_000)]

    # Encoding
    ohe = OneHotEncoder()
    cat_cols = ["Education", "Living_With"]
    enc_cols = ohe.fit_transform(df_cleaned[cat_cols])
    enc_df = pd.DataFrame(enc_cols.toarray(), columns=ohe.get_feature_names_out(cat_cols), index=df_cleaned.index)
    df_encoded = pd.concat([df_cleaned.drop(columns=cat_cols), enc_df], axis=1)

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_encoded)

    # PCA
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    return df_encoded, X_pca, pca

df_encoded, X_pca, pca = load_and_process()

# ---- Sidebar ----
st.sidebar.header("Configuration")
algorithm = st.sidebar.selectbox("Clustering Algorithm", ["KMeans", "Agglomerative Clustering"])
n_clusters = st.sidebar.slider("Number of Clusters", 2, 8, 4)

# ---- Dataset Overview ----
st.header("1. Dataset Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Records", len(df_encoded))
col2.metric("Features", df_encoded.shape[1])
col3.metric("PCA Variance Explained", f"{pca.explained_variance_ratio_.sum()*100:.1f}%")

# ---- Elbow + Silhouette ----
st.header("2. Optimal K Analysis")

@st.cache_data
def compute_k_analysis(X_pca):
    wcss = []
    sil_scores = []
    for k in range(1, 11):
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit_predict(X_pca)
        wcss.append(km.inertia_)
        if k >= 2:
            sil_scores.append(silhouette_score(X_pca, labels))
    knee = KneeLocator(range(1, 11), wcss, curve="convex", direction="decreasing")
    return wcss, sil_scores, knee.elbow

wcss, sil_scores, optimal_k = compute_k_analysis(X_pca)

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    ax.plot(range(1, 11), wcss, marker='o', color='blue')
    ax.axvline(x=optimal_k, color='red', linestyle='--', label=f'Optimal K={optimal_k}')
    ax.set_xlabel("K")
    ax.set_ylabel("WCSS")
    ax.set_title("Elbow Method")
    ax.legend()
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots()
    ax.plot(range(2, 11), sil_scores, marker='o', color='green')
    ax.set_xlabel("K")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Analysis")
    st.pyplot(fig)

st.info(f"Optimal K determined by Elbow Method: **{optimal_k}**")

# ---- Clustering ----
st.header("3. Clustering Results")

if algorithm == "KMeans":
    model = KMeans(n_clusters=n_clusters, random_state=42)
else:
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")

labels = model.fit_predict(X_pca)
df_encoded["cluster"] = labels

pal = ["red", "blue", "yellow", "green", "purple", "orange", "pink", "brown"]

# 3D scatter
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection="3d")
for i in range(n_clusters):
    mask = labels == i
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2], label=f"Cluster {i}", s=20)
ax.set_xlabel("PCA1")
ax.set_ylabel("PCA2")
ax.set_zlabel("PCA3")
ax.set_title(f"3D Cluster Visualization — {algorithm}")
ax.legend()
st.pyplot(fig)

# ---- Cluster Characterization ----
st.header("4. Cluster Characterization")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    sns.countplot(x=df_encoded["cluster"], palette=pal[:n_clusters], hue=df_encoded["cluster"], ax=ax, legend=False)
    ax.set_title("Cluster Sizes")
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots()
    sns.scatterplot(x=df_encoded["Total_Spending"], y=df_encoded["Income"],
                    hue=df_encoded["cluster"], palette=pal[:n_clusters], ax=ax)
    ax.set_title("Income vs Total Spending by Cluster")
    st.pyplot(fig)

# ---- Cluster Summary ----
st.header("5. Cluster Summary")
summary_cols = ["Income", "Total_Spending", "Age", "Customer_Tenure_Days", "Total_Children", "cluster"]
cluster_summary = df_encoded[summary_cols].groupby("cluster").mean().round(2)
st.dataframe(cluster_summary, use_container_width=True)

# ---- Business Interpretation ----
st.header("6. Business Interpretation")
st.markdown("""
| Cluster | Profile | Marketing Strategy |
|---|---|---|
| 0 | High income, high spending, low children | Premium loyalty rewards, exclusive offers |
| 1 | Low income, discount-driven, high children | Budget deals, family bundles |
| 2 | Mid income, moderate spending, long tenure | Retention campaigns, upsell opportunities |
| 3 | Young, low tenure, low spending | Onboarding offers, engagement campaigns |
""")

st.markdown("---")
st.markdown("Built by [Rithvik Burri](https://github.com/Rithvik911) | SmartCart Customer Segmentation System")
