import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# ======================================
# PAGE CONFIGURATION
# ======================================

st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide"
)

# ======================================
# CUSTOM CSS
# ======================================

st.markdown("""
<style>

.main {
    background-color: #f4f6f9;
}

.title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #6C63FF;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: gray;
    margin-bottom: 25px;
}

.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 0px 12px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)

# ======================================
# TITLE
# ======================================

st.markdown(
    '<p class="title">🌸 Iris Flower Classification</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning Dashboard using Streamlit</p>',
    unsafe_allow_html=True
)

# ======================================
# LOAD DATASET
# ======================================

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

# ======================================
# DATASET INFORMATION
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📊 Dataset Overview")

st.write("Dataset Rows and Columns:")

st.write(df.shape)

st.write("First 10 Rows")

st.dataframe(df.head(10))

st.write("Dataset Description")

st.write(df.describe())

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# SPECIES DISTRIBUTION
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🌺 Species Distribution")

fig1, ax1 = plt.subplots()

sns.countplot(
    x='species',
    data=df,
    ax=ax1
)

st.pyplot(fig1)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# FEATURE CORRELATION HEATMAP
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🔥 Feature Correlation Heatmap")

fig2, ax2 = plt.subplots(figsize=(8,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm',
    ax=ax2
)

st.pyplot(fig2)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# PAIR PLOT
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📈 Pair Plot Visualization")

pairplot = sns.pairplot(
    df,
    hue='species'
)

st.pyplot(pairplot)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# FEATURES AND TARGET
# ======================================

X = iris.data
y = iris.target

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# MODEL TRAINING
# ======================================

model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

# ======================================
# PREDICTIONS
# ======================================

y_pred = model.predict(X_test)

# ======================================
# MODEL ACCURACY
# ======================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

col1, col2 = st.columns(2)

with col1:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("✅ Model Accuracy")

    st.metric(
        label="Accuracy",
        value=f"{accuracy*100:.2f}%"
    )

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# CONFUSION MATRIX
# ======================================

with col2:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🧠 Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig3, ax3 = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax3
    )

    st.pyplot(fig3)

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# SIDEBAR INPUT PARAMETERS
# ======================================

st.sidebar.header("🌼 Input Parameters")

sl = st.sidebar.slider(
    "Sepal Length",
    4.0,
    8.0,
    5.1
)

sw = st.sidebar.slider(
    "Sepal Width",
    2.0,
    5.0,
    3.5
)

pl = st.sidebar.slider(
    "Petal Length",
    1.0,
    7.0,
    1.4
)

pw = st.sidebar.slider(
    "Petal Width",
    0.1,
    3.0,
    0.2
)

input_data = [[sl, sw, pl, pw]]

# ======================================
# INPUT PARAMETERS DISPLAY
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📝 Input Parameters")

input_df = pd.DataFrame(
    input_data,
    columns=iris.feature_names
)

st.write(input_df)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# PREDICTION
# ======================================

prediction = model.predict(input_data)

flower_name = iris.target_names[prediction[0]]

# ======================================
# PREDICTION RESULT
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🌸 Predicted Result")

st.success(
    f"Predicted Flower Species: {flower_name}"
)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# PREDICTIVE VISUALIZATION
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📌 Predictive Visualization")

fig4, ax4 = plt.subplots()

sns.scatterplot(
    x=df.iloc[:,0],
    y=df.iloc[:,1],
    hue=df["species"],
    ax=ax4
)

plt.scatter(
    sl,
    sw,
    color='red',
    s=200,
    label='Predicted Input'
)

plt.legend()

st.pyplot(fig4)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# FOOTER
# ======================================

st.markdown("""
<hr>

""", unsafe_allow_html=True)