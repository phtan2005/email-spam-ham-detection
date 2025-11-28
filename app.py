import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle
import os
from datetime import datetime
import imaplib
import email
from email.header import decode_header
import requests
import json

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="📧 Email Spam Classifier + Chatbot",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===================== CSS TUỲ CHỈNH - GIỐNG CHƯƠNG TRÌNH ĐẦU =====================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 0;
    }
    
    .block-container {
        padding: 2rem 3rem;
        max-width: 1400px;
    }
    
    /* Header Card */
    .header-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    
    .header-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        text-align: center;
    }
    
    .header-subtitle {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    /* Content Cards */
    .content-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2);
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .content-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 50px rgba(0, 0, 0, 0.3);
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
        transition: transform 0.3s ease;
        border: none;
    }
    
    .metric-card:hover {
        transform: scale(1.05);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0.5rem 0;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: rgba(255, 255, 255, 0.9);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Sidebar */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .css-1d391kg .stRadio label, [data-testid="stSidebar"] .stRadio label {
        color: white !important;
        font-weight: 600;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    
    .css-1d391kg .stRadio label:hover, [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(255, 255, 255, 0.2);
    }
    
    /* Email Items */
    .email-item {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    .email-item:hover {
        transform: translateX(5px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15);
    }
    
    /* Chat Bubbles */
    .user-msg {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 18px 18px 4px 18px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        max-width: 80%;
        margin-left: auto;
    }
    
    .bot-msg {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        color: #2d3748;
        padding: 1rem 1.5rem;
        border-radius: 18px 18px 18px 4px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        max-width: 80%;
        margin-right: auto;
    }
    
    .chat-time {
        font-size: 0.75rem;
        color: #718096;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    /* Status Badges */
    .status-spam {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.4);
    }
    
    .status-ham {
        background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(81, 207, 102, 0.4);
    }
    
    /* Headings */
    h1, h2, h3 {
        color: #2d3748;
        font-weight: 700;
    }
    
    /* Text Areas & Inputs */
    .stTextArea textarea, .stTextInput input {
        border-radius: 10px;
        border: 2px solid #e2e8f0;
        transition: all 0.3s ease;
    }
    
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Progress Bar */
    .stProgress > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Info Boxes */
    .stAlert {
        border-radius: 12px;
        border: none;
    }
    
    /* Dataframes */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
    }
    
    /* Feature Cards */
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        transition: all 0.3s ease;
        height: 100%;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    
    .feature-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    
    .feature-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #2d3748;
        margin-bottom: 0.5rem;
    }
    
    .feature-desc {
        color: #718096;
        font-size: 0.95rem;
    }
    </style>
""", unsafe_allow_html=True)

# ===================== MODEL SETUP =====================
MODEL_FILE = "model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"

def load_model():
    try:
        if os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
            with open(MODEL_FILE, "rb") as f:
                model = pickle.load(f)
            with open(VECTORIZER_FILE, "rb") as f:
                vectorizer = pickle.load(f)
            return model, vectorizer
    except (EOFError, pickle.UnpicklingError):
        st.warning("⚠️ Model file bị lỗi, vui lòng train lại.")
    return None, None

def save_model(model, vectorizer):
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

# ===================== KHỞI TẠO SESSION STATE =====================
if 'model' not in st.session_state:
    st.session_state.model = None
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None
if 'accuracy' not in st.session_state:
    st.session_state.accuracy = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = {}
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# ===================== SIDEBAR =====================
with st.sidebar:
    st.markdown("### ⚙️ NAVIGATION")
    tab = st.radio(
        "",
        ["🏠 Trang chủ", "📚 Huấn luyện", "🔍 Dự đoán", 
         "📬 Kết nối Email", "💬 Chatbot AI", "📊 Thống kê"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    if st.session_state.get('model') is not None:
        st.success("✅ Model Ready")
        if st.session_state.get('accuracy'):
            st.metric("Accuracy", f"{st.session_state.accuracy:.1%}")
    else:
        st.warning("⚠️ No Model")

# ===================== HEADER =====================
st.markdown("""
    <div class="header-card">
        <h1 class="header-title">📧 Email Spam Classifier + 💬 AI Assistant</h1>
        <p class="header-subtitle">Phân loại email thông minh với Machine Learning & AI Chatbot</p>
    </div>
""", unsafe_allow_html=True)

# ============ TRANG CHỦ ============
if tab == "🏠 Trang chủ":
    # Hero Section
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("""
        <div class="content-card">
            <h2>🎯 Về dự án</h2>
            <p style="font-size: 1.1rem; line-height: 1.8; color: #4a5568;">
                <strong>Email Spam Classifier + AI Assistant</strong> là ứng dụng phân loại email tự động 
                kết hợp trợ lý AI thông minh sử dụng Groq API.
            </p>
            <br>
            <h3>✨ Tính năng chính:</h3>
            <ul style="font-size: 1rem; line-height: 2; color: #4a5568;">
                <li>🤖 Phân loại email Spam/Ham tự động</li>
                <li>🧠 Thuật toán Naive Bayes</li>
                <li>📊 TF-IDF Feature Extraction</li>
                <li>📧 Kết nối trực tiếp email server</li>
                <li>💬 Chatbot AI với Groq</li>
                <li>📈 Thống kê và phân tích chi tiết</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="content-card">
            <h2>📖 Hướng dẫn sử dụng</h2>
            <br>
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 1rem; border-radius: 10px; margin-bottom: 1rem; color: white;">
                <h4 style="margin: 0; color: white;">🚀 Bước 1: Huấn luyện mô hình</h4>
                <p style="margin: 0.5rem 0 0 0; color: rgba(255,255,255,0.9);">
                    Upload file CSV và train model
                </p>
            </div>
            
            <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                        padding: 1rem; border-radius: 10px; margin-bottom: 1rem; color: white;">
                <h4 style="margin: 0; color: white;">🎓 Bước 2: Dự đoán email</h4>
                <p style="margin: 0.5rem 0 0 0; color: rgba(255,255,255,0.9);">
                    Kiểm tra email mới với model
                </p>
            </div>
            
            <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
                        padding: 1rem; border-radius: 10px; margin-bottom: 1rem; color: white;">
                <h4 style="margin: 0; color: white;">🔍 Bước 3: Chat với AI</h4>
                <p style="margin: 0.5rem 0 0 0; color: rgba(255,255,255,0.9);">
                    Hỏi đáp về spam detection
                </p>
            </div>
            
            <div style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%); 
                        padding: 1rem; border-radius: 10px; color: white;">
                <h4 style="margin: 0; color: white;">📊 Bước 4: Xem thống kê</h4>
                <p style="margin: 0.5rem 0 0 0; color: rgba(255,255,255,0.9);">
                    Đánh giá hiệu suất mô hình
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Feature Cards
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    features = [
        ("🎯", "Độ chính xác cao", "Accuracy > 95%"),
        ("⚡", "Xử lý nhanh", "Real-time prediction"),
        ("🔒", "Bảo mật", "An toàn dữ liệu"),
        ("🤖", "AI Assistant", "Groq AI tích hợp")
    ]
    
    for col, (icon, title, desc) in zip([col1, col2, col3, col4], features):
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <div class="feature-icon">{icon}</div>
                <div class="feature-title">{title}</div>
                <div class="feature-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

# ============ HUẤN LUYỆN ============
elif tab == "📚 Huấn luyện":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.markdown("## 📚 Huấn luyện Mô hình")
    
    uploaded_file = st.file_uploader(
        "📁 Upload file CSV của bạn", 
        type=['csv'],
        help="File CSV cần có 2 cột: 'text' và 'label'"
    )
    
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("✅ Đã tải file thành công!")
            
            # Display metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Tổng Email</div>
                    <div class="metric-value">{len(df)}</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                spam_count = (df['label'] == 'spam').sum()
                st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);">
                    <div class="metric-label">Spam</div>
                    <div class="metric-value">{spam_count}</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                ham_count = (df['label'] == 'ham').sum()
                st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%);">
                    <div class="metric-label">Ham</div>
                    <div class="metric-value">{ham_count}</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.dataframe(df.head(10), use_container_width=True)
            
            if 'text' not in df.columns or 'label' not in df.columns:
                st.error("❌ File cần có cột 'text' và 'label'")
            else:
                df = df.dropna(subset=['text', 'label'])
                X = df['text']
                y = df['label']
                
                st.markdown("### ⚙️ Cấu hình Training")
                col1, col2, col3 = st.columns(3)
                with col1:
                    test_size = st.slider("Test size (%)", 10, 50, 20) / 100
                with col2:
                    random_state = st.number_input("Random state", 1, 100, 42)
                with col3:
                    max_features = st.slider("Max features", 100, 5000, 2000)
                
                if st.button("🚀 BẮT ĐẦU HUẤN LUYỆN"):
                    with st.spinner("⏳ Đang huấn luyện mô hình..."):
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=test_size, random_state=random_state
                        )
                        
                        vectorizer = TfidfVectorizer(
                            max_features=max_features,
                            stop_words='english',
                            lowercase=True
                        )
                        X_train_tfidf = vectorizer.fit_transform(X_train)
                        X_test_tfidf = vectorizer.transform(X_test)
                        
                        model = MultinomialNB()
                        model.fit(X_train_tfidf, y_train)
                        y_pred = model.predict(X_test_tfidf)
                        
                        st.session_state.model = model
                        st.session_state.vectorizer = vectorizer
                        
                        accuracy = accuracy_score(y_test, y_pred)
                        precision = precision_score(y_test, y_pred, pos_label='spam')
                        recall = recall_score(y_test, y_pred, pos_label='spam')
                        f1 = f1_score(y_test, y_pred, pos_label='spam')
                        
                        st.session_state.accuracy = accuracy
                        st.session_state.metrics = {
                            'accuracy': accuracy,
                            'precision': precision,
                            'recall': recall,
                            'f1': f1
                        }
                        
                        st.success("✅ Huấn luyện hoàn tất!")
                        st.balloons()
                        
                        # Display results
                        col1, col2, col3, col4 = st.columns(4)
                        metrics_data = [
                            (accuracy, "Accuracy", "#667eea"),
                            (precision, "Precision", "#f093fb"),
                            (recall, "Recall", "#4facfe"),
                            (f1, "F1-Score", "#43e97b")
                        ]
                        
                        for col, (value, label, color) in zip([col1, col2, col3, col4], metrics_data):
                            with col:
                                st.markdown(f"""
                                <div class="metric-card" style="background: linear-gradient(135deg, {color} 0%, {color}cc 100%);">
                                    <div class="metric-label">{label}</div>
                                    <div class="metric-value">{value:.1%}</div>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown("### 🎯 Confusion Matrix")
                        cm = confusion_matrix(y_test, y_pred)
                        cm_df = pd.DataFrame(
                            cm,
                            index=['Actual Ham', 'Actual Spam'],
                            columns=['Predicted Ham', 'Predicted Spam']
                        )
                        st.dataframe(cm_df, use_container_width=True)
                        
                        # Save model
                        save_model(model, vectorizer)
                        st.info("💾 Model đã được lưu thành công!")
                        
        except Exception as e:
            st.error(f"❌ Lỗi: {str(e)}")
    else:
        st.info("""
        📋 **Định dạng file CSV yêu cầu:**
        
        ```csv
        text,label
        "This is a legitimate email",ham
        "Buy now! Limited offer!",spam
        "Meeting tomorrow at 3pm",ham
        ```
        """)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============ DỰ ĐOÁN ============
elif tab == "🔍 Dự đoán":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.markdown("## 🔍 Dự đoán Email")
    
    model, vectorizer = load_model()
    if model:
        st.session_state.model = model
        st.session_state.vectorizer = vectorizer
    
    if st.session_state.model is None:
        st.warning("⚠️ Vui lòng huấn luyện mô hình trước khi sử dụng!")
    else:
        col1, col2 = st.columns([3, 1])
        
        with col2:
            if st.session_state.accuracy:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Model Accuracy</div>
                    <div class="metric-value">{st.session_state.accuracy:.0%}</div>
                </div>
                """, unsafe_allow_html=True)
                st.success("✅ Model sẵn sàng")
        
        with col1:
            email_text = st.text_area(
                "📧 Nhập nội dung email cần kiểm tra:",
                placeholder="Paste email content here...",
                height=250
            )
        
        if st.button("🎯 PHÂN LOẠI EMAIL"):
            if email_text.strip():
                with st.spinner("⏳ Đang phân tích email..."):
                    email_tfidf = st.session_state.vectorizer.transform([email_text])
                    prediction = st.session_state.model.predict(email_tfidf)[0]
                    probabilities = st.session_state.model.predict_proba(email_tfidf)[0]
                    
                    st.session_state.prediction_history.append({
                        'time': datetime.now().strftime("%H:%M:%S"),
                        'prediction': prediction,
                        'confidence': max(probabilities)
                    })
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    if prediction == 'spam':
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
                                    padding: 2rem; border-radius: 15px; text-align: center;
                                    box-shadow: 0 10px 30px rgba(255, 107, 107, 0.4);">
                            <h1 style="color: white; margin: 0; font-size: 3rem;">🚨</h1>
                            <h2 style="color: white; margin: 0.5rem 0;">SPAM DETECTED</h2>
                            <p style="color: white; font-size: 1.5rem; margin: 0;">
                                Confidence: {probabilities[1]:.1%}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%);
                                    padding: 2rem; border-radius: 15px; text-align: center;
                                    box-shadow: 0 10px 30px rgba(81, 207, 102, 0.4);">
                            <h1 style="color: white; margin: 0; font-size: 3rem;">✅</h1>
                            <h2 style="color: white; margin: 0.5rem 0;">LEGITIMATE EMAIL</h2>
                            <p style="color: white; font-size: 1.5rem; margin: 0;">
                                Confidence: {probabilities[0]:.1%}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%);">
                            <div class="metric-label">Ham Probability</div>
                            <div class="metric-value">{probabilities[0]:.1%}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"""
                        <div class="metric-card" style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);">
                            <div class="metric-label">Spam Probability</div>
                            <div class="metric-value">{probabilities[1]:.1%}</div>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.error("❌ Vui lòng nhập nội dung email")
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============ KẾT NỐI EMAIL ============
elif tab == "📬 Kết nối Email":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.markdown("## 📬 Kết nối Email Server")
    
    if st.session_state.model is None:
        st.warning("⚠️ Vui lòng huấn luyện mô hình trước!")
    else:
        st.info("🔐 **Lưu ý:** Với Gmail, bạn cần sử dụng App Password thay vì mật khẩu thường")
        
        col1, col2 = st.columns(2)
        
        with col1:
            email_address = st.text_input("📧 Email Address", placeholder="your.email@gmail.com")
            email_password = st.text_input("🔑 Password / App Password", type="password")
            
        with col2:
            imap_server = st.text_input("🌐 IMAP Server", value="imap.gmail.com")
            num_emails = st.number_input("📨 Số email cần quét", min_value=1, max_value=50, value=10)
        
        if st.button("🔗 KẾT NỐI VÀ QUÉT"):
            if email_address and email_password:
                try:
                    with st.spinner("🔄 Đang kết nối đến email server..."):
                        mail = imaplib.IMAP4_SSL(imap_server)
                        mail.login(email_address, email_password)
                        mail.select('inbox')
                        
                        st.success("✅ Kết nối thành công!")
                        
                        status, messages = mail.search(None, 'ALL')
                        email_ids = messages[0].split()[-num_emails:]
                        
                        results = []
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for idx, email_id in enumerate(email_ids):
                            status_text.text(f"📧 Đang xử lý email {idx + 1}/{len(email_ids)}...")
                            
                            status, msg_data = mail.fetch(email_id, '(RFC822)')
                            
                            for response_part in msg_data:
                                if isinstance(response_part, tuple):
                                    msg = email.message_from_bytes(response_part[1])
                                    
                                    subject = decode_header(msg["Subject"])[0][0]
                                    if isinstance(subject, bytes):
                                        subject = subject.decode()
                                    
                                    body = ""
                                    if msg.is_multipart():
                                        for part in msg.walk():
                                            if part.get_content_type() == "text/plain":
                                                try:
                                                    body = part.get_payload(decode=True).decode()
                                                    break
                                                except:
                                                    pass
                                    else:
                                        try:
                                            body = msg.get_payload(decode=True).decode()
                                        except:
                                            body = ""
                                    
                                    email_content = f"{subject} {body}"
                                    email_tfidf = st.session_state.vectorizer.transform([email_content])
                                    prediction = st.session_state.model.predict(email_tfidf)[0]
                                    probabilities = st.session_state.model.predict_proba(email_tfidf)[0]
                                    
                                    results.append({
                                        'subject': subject[:60] + "..." if len(subject) > 60 else subject,
                                        'from': msg.get("From", "Unknown"),
                                        'prediction': prediction,
                                        'confidence': max(probabilities) * 100
                                    })
                            
                            progress_bar.progress((idx + 1) / len(email_ids))
                        
                        status_text.empty()
                        mail.close()
                        mail.logout()
                        
                        st.markdown("### 📊 Kết quả phân tích")
                        
                        spam_count = sum(1 for r in results if r['prediction'] == 'spam')
                        ham_count = len(results) - spam_count
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-label">Tổng Email</div>
                                <div class="metric-value">{len(results)}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        with col2:
                            st.markdown(f"""
                            <div class="metric-card" style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);">
                                <div class="metric-label">Spam</div>
                                <div class="metric-value">{spam_count}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        with col3:
                            st.markdown(f"""
                            <div class="metric-card" style="background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%);">
                                <div class="metric-label">Ham</div>
                                <div class="metric-value">{ham_count}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        for result in results:
                            icon = "🚨" if result['prediction'] == 'spam' else "✅"
                            label_class = "status-spam" if result['prediction'] == 'spam' else "status-ham"
                            label_text = "SPAM" if result['prediction'] == 'spam' else "HAM"
                            
                            with st.expander(f"{icon} {result['subject']}", expanded=False):
                                st.markdown(f"""
                                <div style="padding: 1rem;">
                                    <p><strong>From:</strong> {result['from']}</p>
                                    <p><strong>Status:</strong> <span class="{label_class}">{label_text}</span></p>
                                    <p><strong>Confidence:</strong> {result['confidence']:.1f}%</p>
                                </div>
                                """, unsafe_allow_html=True)
                        
                except imaplib.IMAP4.error:
                    st.error("❌ Lỗi xác thực! Vui lòng kiểm tra lại email và password")
                except Exception as e:
                    st.error(f"❌ Lỗi: {str(e)}")
            else:
                st.error("❌ Vui lòng nhập đầy đủ thông tin")
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============ CHATBOT AI ============
elif tab == "💬 Chatbot AI":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.markdown("## 💬 Chat với AI Assistant")
    st.markdown("Hỏi đáp về spam detection, email security, hoặc bất kỳ chủ đề nào!")
    
    # API Key setup
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    
    if not GROQ_API_KEY:
        st.error("""
        ⚠️ **Chưa cấu hình API Key!**
        
        Thêm Groq API Key vào:
        - File `.streamlit/secrets.toml`: `GROQ_API_KEY = "your-key-here"`
        - Hoặc biến môi trường: `GROQ_API_KEY`
        """)
    
    # Chat input - sử dụng form để tránh rerun liên tục
    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "💬 Nhập câu hỏi của bạn:",
            placeholder="Ví dụ: Làm thế nào để nhận biết email spam?",
            key="chat_input"
        )
        
        col1, col2 = st.columns([1, 1])
        with col1:
            send_button = st.form_submit_button("🚀 Gửi tin nhắn", use_container_width=True)
        with col2:
            clear_button = st.form_submit_button("🧹 Xoá lịch sử", use_container_width=True)
    
    # Xử lý clear history
    if clear_button:
        st.session_state.chat_history = []
        st.rerun()
    
    # Xử lý gửi tin nhắn
    if send_button and user_input.strip():
        if not GROQ_API_KEY:
            st.error("❌ Vui lòng cấu hình Groq API Key trước khi sử dụng chatbot!")
        else:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input,
                "time": datetime.now().strftime("%H:%M:%S")
            })
            
            with st.spinner("🤖 AI đang suy nghĩ..."):
                try:
                    headers = {
                        "Authorization": f"Bearer {GROQ_API_KEY}",
                        "Content-Type": "application/json"
                    }
                    
                    # Prepare conversation history
                    messages = [
                        {
                            "role": "system",
                            "content": """Bạn là trợ lý AI chuyên gia về phát hiện spam email và bảo mật. 
                            Hãy trả lời một cách hữu ích, thân thiện và chuyên nghiệp. 
                            Nếu được hỏi về spam detection, hãy đưa ra các mẹo và giải thích rõ ràng."""
                        }
                    ]
                    
                    # Add conversation history (last 6 messages to avoid token limits)
                    for msg in st.session_state.chat_history[-6:]:
                        messages.append({
                            "role": msg["role"],
                            "content": msg["content"]
                        })
                    
                    payload = {
                        "model": "llama-3.1-8b-instant",
                        "messages": messages,
                        "temperature": 0.7,
                        "max_tokens": 1024
                    }
                    
                    response = requests.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        bot_response = response.json()["choices"][0]["message"]["content"]
                        
                        # Add bot response to history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": bot_response,
                            "time": datetime.now().strftime("%H:%M:%S")
                        })
                        
                    else:
                        error_msg = f"❌ Lỗi API: {response.status_code} - {response.text}"
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": error_msg,
                            "time": datetime.now().strftime("%H:%M:%S")
                        })
                        
                except Exception as e:
                    error_msg = f"❌ Lỗi kết nối: {str(e)}"
                    st.session_state.chat_history.append({
                        "role": "assistant", 
                        "content": error_msg,
                        "time": datetime.now().strftime("%H:%M:%S")
                    })
            
            st.rerun()
    
    # Display chat history
    st.markdown("---")
    st.markdown("### 📝 Lịch sử trò chuyện")
    
    if not st.session_state.chat_history:
        st.info("💡 Chưa có tin nhắn nào. Hãy bắt đầu trò chuyện với AI!")
    else:
        # Hiển thị tin nhắn theo thứ tự thời gian
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="user-msg">
                    <div style="display: flex; justify-content: space-between; align-items: start;">
                        <div style="flex: 1;">
                            <strong>🧑 Bạn:</strong><br>
                            {msg["content"]}
                        </div>
                    </div>
                    <div style="text-align: right; font-size: 0.75rem; margin-top: 0.5rem; opacity: 0.7;">
                        {msg["time"]}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="bot-msg">
                    <div style="display: flex; justify-content: space-between; align-items: start;">
                        <div style="flex: 1;">
                            <strong>🤖 AI Assistant:</strong><br>
                            {msg["content"]}
                        </div>
                    </div>
                    <div style="text-align: left; font-size: 0.75rem; margin-top: 0.5rem; opacity: 0.7;">
                        {msg["time"]}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ============ THỐNG KÊ ============
elif tab == "📊 Thống kê":
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    st.markdown("## 📊 Thống kê & Hiệu suất Mô hình")
    
    if st.session_state.model is None:
        st.warning("⚠️ Vui lòng huấn luyện mô hình trước!")
    else:
        metrics = st.session_state.metrics
        
        # Performance Metrics
        col1, col2, col3, col4 = st.columns(4)
        metrics_data = [
            (metrics['accuracy'], "Accuracy", "🎯", "#667eea"),
            (metrics['precision'], "Precision", "🎪", "#f093fb"),
            (metrics['recall'], "Recall", "🔍", "#4facfe"),
            (metrics['f1'], "F1-Score", "⚖️", "#43e97b")
        ]
        
        for col, (value, label, icon, color) in zip([col1, col2, col3, col4], metrics_data):
            with col:
                st.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, {color} 0%, {color}cc 100%);">
                    <div style="font-size: 2rem;">{icon}</div>
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value:.1%}</div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Prediction History
        if st.session_state.prediction_history:
            st.markdown("### 📝 Lịch sử dự đoán gần đây")
            history_df = pd.DataFrame(st.session_state.prediction_history[-10:])
            history_df['confidence'] = history_df['confidence'].apply(lambda x: f"{x:.1%}")
            history_df.columns = ['Thời gian', 'Kết quả', 'Độ tin cậy']
            st.dataframe(history_df, use_container_width=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Information Cards
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="content-card" style="background: linear-gradient(135deg, #667eea20 0%, #764ba220 100%);">
                <h3>📖 Naive Bayes Algorithm</h3>
                <p style="line-height: 1.8; color: #4a5568;">
                    Thuật toán phân loại xác suất dựa trên định lý Bayes với giả định 
                    độc lập mạnh giữa các đặc trưng.
                </p>
                <br>
                <h4>✨ Ưu điểm:</h4>
                <ul style="line-height: 1.8; color: #4a5568;">
                    <li>🚀 Huấn luyện và dự đoán nhanh</li>
                    <li>📚 Hiệu quả với dữ liệu văn bản</li>
                    <li>💡 Đơn giản, dễ hiểu và triển khai</li>
                    <li>🎯 Hoạt động tốt với dữ liệu nhiều chiều</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="content-card" style="background: linear-gradient(135deg, #4facfe20 0%, #00f2fe20 100%);">
                <h3>🔬 TF-IDF Vectorization</h3>
                <p style="line-height: 1.8; color: #4a5568;">
                    Term Frequency - Inverse Document Frequency: Phương pháp trích xuất 
                    đặc trưng từ văn bản thành vector số.
                </p>
                <br>
                <h4>🎯 Chức năng:</h4>
                <ul style="line-height: 1.8; color: #4a5568;">
                    <li>📊 Trích xuất đặc trưng văn bản</li>
                    <li>⚖️ Tính trọng số quan trọng của từ</li>
                    <li>🔢 Chuyển đổi text thành vector</li>
                    <li>🎨 Giảm nhiễu và từ phổ biến</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Metrics Explanation
        st.markdown("""
        <div class="content-card">
            <h3>📈 Giải thích các chỉ số đánh giá</h3>
            <br>
            <div style="display: grid; gap: 1rem;">
                <div style="background: #f7fafc; padding: 1rem; border-radius: 8px; border-left: 4px solid #667eea;">
                    <strong style="color: #667eea;">🎯 Accuracy (Độ chính xác):</strong>
                    <p style="margin: 0.5rem 0 0 0; color: #4a5568;">
                        Tỷ lệ phần trăm các dự đoán đúng trên tổng số dự đoán.
                        <br><em>Công thức: (TP + TN) / (TP + TN + FP + FN)</em>
                    </p>
                </div>
                
                <div style="background: #f7fafc; padding: 1rem; border-radius: 8px; border-left: 4px solid #f093fb;">
                    <strong style="color: #f093fb;">🎪 Precision (Độ chính xác dương):</strong>
                    <p style="margin: 0.5rem 0 0 0; color: #4a5568;">
                        Trong số các email được dự đoán là spam, có bao nhiêu thực sự là spam.
                        <br><em>Công thức: TP / (TP + FP)</em>
                    </p>
                </div>
                
                <div style="background: #f7fafc; padding: 1rem; border-radius: 8px; border-left: 4px solid #4facfe;">
                    <strong style="color: #4facfe;">🔍 Recall (Độ phủ):</strong>
                    <p style="margin: 0.5rem 0 0 0; color: #4a5568;">
                        Trong số tất cả email spam thực tế, có bao nhiêu được phát hiện đúng.
                        <br><em>Công thức: TP / (TP + FN)</em>
                    </p>
                </div>
                
                <div style="background: #f7fafc; padding: 1rem; border-radius: 8px; border-left: 4px solid #43e97b;">
                    <strong style="color: #43e97b;">⚖️ F1-Score:</strong>
                    <p style="margin: 0.5rem 0 0 0; color: #4a5568;">
                        Trung bình điều hòa giữa Precision và Recall, cân bằng giữa hai chỉ số.
                        <br><em>Công thức: 2 × (Precision × Recall) / (Precision + Recall)</em>
                    </p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ===================== FOOTER =====================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
    <div style='text-align: center; padding: 2rem; background: rgba(255, 255, 255, 0.95); 
                border-radius: 15px; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);'>
        <p style='margin: 0; color: #4a5568; font-size: 1rem;'>
            <strong>📧 Email Spam Classifier + 💬 AI Assistant</strong>
        </p>
        <p style='margin: 0.5rem 0 0 0; color: #718096;'>
            Powered by Naive Bayes & Groq AI | Machine Learning Application
        </p>
    </div>
""", unsafe_allow_html=True)