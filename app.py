import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Grade Predictor",
    page_icon="🎓",
    layout="wide",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #666; font-size: 1rem; margin-bottom: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem 1.5rem; border-radius: 12px;
        border-left: 4px solid #667eea;
    }
    .predict-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; padding: 1.5rem; border-radius: 16px;
        text-align: center; font-size: 2rem; font-weight: 700;
    }
    .stTab [data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Data loading & preprocessing ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("student_data.csv")
    return df

@st.cache_resource
def train_models(df):
    df_enc = df.copy()
    le = LabelEncoder()
    cat_cols = df_enc.select_dtypes(include="object").columns.tolist()
    encoders = {}
    for col in cat_cols:
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = dict(zip(le.classes_, le.transform(le.classes_)))

    X = df_enc.drop(columns=["G3"])
    y = df_enc["G3"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
        "Linear Regression": LinearRegression(),
    }
    results = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        results[name] = {
            "model": m,
            "MAE": round(mean_absolute_error(y_test, preds), 3),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 3),
            "R²": round(r2_score(y_test, preds), 3),
            "y_test": y_test,
            "preds": preds,
        }
    return results, encoders, X.columns.tolist(), cat_cols

df = load_data()
model_results, encoders, feature_cols, cat_cols = train_models(df)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🎓 Student Grade Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict final exam scores using student background & lifestyle factors</p>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("📊 Total Students", len(df))
col2.metric("📋 Features", df.shape[1] - 1)
col3.metric("📈 Avg Final Grade", f"{df['G3'].mean():.1f}/20")
col4.metric("🏆 Best Model R²", f"{max(v['R²'] for v in model_results.values()):.3f}")

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Predict Grade", "📊 Data Explorer", "🤖 Model Performance"])

# ════════════════════════════════════════════════
# TAB 1 — PREDICT
# ════════════════════════════════════════════════
with tab1:
    st.subheader("Enter Student Details")

    chosen_model_name = st.selectbox("Choose Model", list(model_results.keys()), index=0)
    chosen_model = model_results[chosen_model_name]["model"]

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("##### 🏫 School & Demographics")
        school   = st.selectbox("School", ["GP", "MS"])
        sex      = st.selectbox("Sex", ["F", "M"])
        age      = st.slider("Age", 15, 22, 17)
        address  = st.selectbox("Address", ["U", "R"], help="U=Urban, R=Rural")
        famsize  = st.selectbox("Family Size", ["GT3", "LE3"], help="GT3 > 3, LE3 ≤ 3")
        Pstatus  = st.selectbox("Parent Status", ["T", "A"], help="T=Together, A=Apart")

        st.markdown("##### 👨‍👩‍👧 Family Background")
        Medu     = st.slider("Mother Education (0–4)", 0, 4, 2)
        Fedu     = st.slider("Father Education (0–4)", 0, 4, 2)
        Mjob     = st.selectbox("Mother's Job", ["teacher","health","services","at_home","other"])
        Fjob     = st.selectbox("Father's Job", ["teacher","health","services","at_home","other"])
        guardian = st.selectbox("Guardian", ["mother","father","other"])
        famrel   = st.slider("Family Relationship Quality (1–5)", 1, 5, 4)

    with col_r:
        st.markdown("##### 📚 Academic")
        reason     = st.selectbox("Reason for School", ["course","home","reputation","other"])
        traveltime = st.slider("Travel Time (1–4)", 1, 4, 1)
        studytime  = st.slider("Study Time (1–4)", 1, 4, 2)
        failures   = st.slider("Past Failures", 0, 4, 0)
        schoolsup  = st.selectbox("Extra School Support", ["yes","no"])
        famsup     = st.selectbox("Family Educational Support", ["yes","no"])
        paid       = st.selectbox("Paid Extra Classes", ["yes","no"])
        higher     = st.selectbox("Wants Higher Education", ["yes","no"])
        absences   = st.slider("Absences", 0, 93, 4)
        G1         = st.slider("Period 1 Grade (G1)", 0, 20, 10)
        G2         = st.slider("Period 2 Grade (G2)", 0, 20, 11)

        st.markdown("##### 🎮 Lifestyle")
        activities = st.selectbox("Extra-curricular Activities", ["yes","no"])
        nursery    = st.selectbox("Attended Nursery", ["yes","no"])
        internet   = st.selectbox("Internet at Home", ["yes","no"])
        romantic   = st.selectbox("In a Romantic Relationship", ["yes","no"])
        freetime   = st.slider("Free Time (1–5)", 1, 5, 3)
        goout      = st.slider("Going Out (1–5)", 1, 5, 3)
        Dalc       = st.slider("Workday Alcohol Consumption (1–5)", 1, 5, 1)
        Walc       = st.slider("Weekend Alcohol Consumption (1–5)", 1, 5, 1)
        health     = st.slider("Health Status (1–5)", 1, 5, 3)

    if st.button("🔮 Predict Final Grade", type="primary", use_container_width=True):
        raw = {
            "school": school, "sex": sex, "age": age, "address": address,
            "famsize": famsize, "Pstatus": Pstatus, "Medu": Medu, "Fedu": Fedu,
            "Mjob": Mjob, "Fjob": Fjob, "reason": reason, "guardian": guardian,
            "traveltime": traveltime, "studytime": studytime, "failures": failures,
            "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
            "activities": activities, "nursery": nursery, "higher": higher,
            "internet": internet, "romantic": romantic, "famrel": famrel,
            "freetime": freetime, "goout": goout, "Dalc": Dalc, "Walc": Walc,
            "health": health, "absences": absences, "G1": G1, "G2": G2,
        }
        # Encode categoricals
        encoded = {}
        for col in feature_cols:
            val = raw[col]
            if col in encoders:
                encoded[col] = encoders[col].get(str(val), 0)
            else:
                encoded[col] = val
        X_input = pd.DataFrame([encoded])[feature_cols]
        pred = chosen_model.predict(X_input)[0]
        pred = max(0, min(20, round(pred, 1)))

        grade_pct = pred / 20 * 100
        if pred >= 16: label, color = "Excellent 🏆", "#22c55e"
        elif pred >= 12: label, color = "Good 👍", "#3b82f6"
        elif pred >= 10: label, color = "Average 📚", "#f59e0b"
        else: label, color = "Needs Support ⚠️", "#ef4444"

        st.markdown(f"""
        <div style="background:linear-gradient(135deg,{color}88,{color}44);
             border-left:6px solid {color}; padding:1.5rem; border-radius:16px;
             text-align:center; margin-top:1rem;">
            <div style="font-size:3rem;font-weight:900;color:{color}">{pred}/20</div>
            <div style="font-size:1.3rem;font-weight:600;color:#333">{label}</div>
            <div style="font-size:0.9rem;color:#666;margin-top:0.5rem">
                Model: {chosen_model_name} &nbsp;|&nbsp; Percentile ≈ {grade_pct:.0f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Progress bar
        st.markdown(f"**Grade out of 20:**")
        st.progress(pred / 20)

# ════════════════════════════════════════════════
# TAB 2 — EDA
# ════════════════════════════════════════════════
with tab2:
    st.subheader("📊 Exploratory Data Analysis")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("##### Final Grade Distribution")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(df["G3"], bins=20, color="#667eea", edgecolor="white", alpha=0.85)
        ax.set_xlabel("G3 — Final Grade"); ax.set_ylabel("Count")
        ax.set_title("Distribution of G3"); ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with c2:
        st.markdown("##### Grade by Sex")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        df.groupby("sex")["G3"].plot(kind="hist", bins=15, alpha=0.7,
                                      legend=True, ax=ax, color=["#667eea","#f472b6"])
        ax.set_xlabel("G3"); ax.set_title("Grade Distribution by Sex")
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("##### Study Time vs Final Grade")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        df.boxplot(column="G3", by="studytime", ax=ax, patch_artist=True)
        ax.set_xlabel("Study Time (1–4)"); ax.set_ylabel("G3")
        ax.set_title(""); plt.suptitle("")
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with c4:
        st.markdown("##### Failures vs Final Grade")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        df.boxplot(column="G3", by="failures", ax=ax, patch_artist=True)
        ax.set_xlabel("Past Failures"); ax.set_ylabel("G3")
        ax.set_title(""); plt.suptitle("")
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("##### Correlation Heatmap — Numeric Features")
    num_df = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    with st.expander("📄 Raw Data Preview"):
        st.dataframe(df, use_container_width=True)
        st.caption(f"Dataset: {df.shape[0]} rows × {df.shape[1]} columns")

# ════════════════════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ════════════════════════════════════════════════
with tab3:
    st.subheader("🤖 Model Comparison & Evaluation")

    metrics_df = pd.DataFrame({
        name: {"MAE": v["MAE"], "RMSE": v["RMSE"], "R²": v["R²"]}
        for name, v in model_results.items()
    }).T.reset_index().rename(columns={"index": "Model"})

    best = metrics_df.loc[metrics_df["R²"].idxmax(), "Model"]
    st.success(f"✅ Best model: **{best}** (R² = {metrics_df[metrics_df['Model']==best]['R²'].values[0]})")
    st.dataframe(metrics_df.style.highlight_max(subset=["R²"], color="#bbf7d0")
                               .highlight_min(subset=["MAE","RMSE"], color="#bbf7d0"),
                 use_container_width=True)

    c5, c6 = st.columns(2)

    with c5:
        st.markdown("##### Actual vs Predicted — Random Forest")
        rf = model_results["Random Forest"]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(rf["y_test"], rf["preds"], alpha=0.6, color="#667eea", edgecolor="white", s=40)
        lims = [0, 20]
        ax.plot(lims, lims, "r--", lw=1.5)
        ax.set_xlabel("Actual G3"); ax.set_ylabel("Predicted G3")
        ax.set_title("Random Forest: Actual vs Predicted")
        ax.grid(alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with c6:
        st.markdown("##### Top 15 Feature Importances — Random Forest")
        rf_model = model_results["Random Forest"]["model"]
        fi = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(5, 4))
        fi.plot(kind="barh", ax=ax, color="#667eea")
        ax.set_title("Feature Importance"); ax.grid(axis="x", alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("##### Residuals — Random Forest")
    residuals = rf["y_test"].values - rf["preds"]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(range(len(residuals)), residuals, color=["#22c55e" if r >= 0 else "#ef4444" for r in residuals], width=1)
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("Sample Index"); ax.set_ylabel("Residual (Actual − Predicted)")
    ax.set_title("Prediction Residuals")
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close()
