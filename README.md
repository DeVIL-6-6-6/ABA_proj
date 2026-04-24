# 🎓 Student Grade Predictor

A Streamlit web app that predicts students' final exam grades (G3) using machine learning.

**[Live Demo →](https://your-app.streamlit.app)** *(update after deployment)*

---

## 📦 Project Structure

```
student_grade_app/
├── app.py               # Main Streamlit application
├── student_data.csv     # Dataset (395 students, 33 features)
├── requirements.txt     # Python dependencies
└── README.md
```

## 🚀 Deploy on Streamlit Cloud (Free)

### Step 1 — Push to GitHub

```bash
# Inside this folder
git init
git add .
git commit -m "first commit"

# Create a new repo on github.com, then:
git remote add origin https://github.com/YOUR_USERNAME/student-grade-predictor.git
git push -u origin main
```

### Step 2 — Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repo → Branch: `main` → Main file: `app.py`
5. Click **Deploy** 🚀

Your app will be live at `https://your-app-name.streamlit.app` in ~2 minutes.

---

## 🖥️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📊 Dataset

**Student Performance Dataset** — Portuguese secondary school students.

| Column | Description |
|--------|-------------|
| `G1`, `G2` | Period 1 & 2 grades (0–20) |
| `G3` | **Target** — Final grade (0–20) |
| `studytime` | Weekly study hours (1–4) |
| `failures` | Number of past class failures |
| `absences` | Number of school absences |
| `Medu`, `Fedu` | Mother/Father education level (0–4) |
| ... | 26 more demographic & lifestyle features |

---

## 🤖 Models Used

| Model | Notes |
|-------|-------|
| **Random Forest** | Best overall performance |
| **Gradient Boosting** | Strong on complex patterns |
| **Linear Regression** | Interpretable baseline |

---

## 🎨 App Features

- **🔮 Predict Tab** — Enter student details → instant grade prediction with colour-coded result
- **📊 EDA Tab** — Grade distributions, box plots, correlation heatmap, raw data view
- **🤖 Model Tab** — Accuracy comparison, actual vs predicted scatter, feature importance, residuals

---

## 📄 License
MIT
