import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud

# --- Page Config ---
st.set_page_config(
    page_title="Support Ticket Intelligence",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #2196F3;
        color: white;
        border: none;
    }
    .stButton>button:hover { background-color: #1976D2; }
    .metric-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 10px;
    }
    .insight-box {
        padding: 15px;
        border-left: 5px solid #FF9800;
        background-color: #FFF3E0;
        border-radius: 5px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Resources (Cached) ---
@st.cache_resource
def load_nltk_resources():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
        nltk.download('punkt_tab')
        nltk.download('stopwords')
        nltk.download('wordnet')
        nltk.download('omw-1.4')
        nltk.download('tokenizers/punkt')

load_nltk_resources()

# --- Preprocessing Function ---
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    clean_tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words]
    return " ".join(clean_tokens)

# --- Load Models (Cached) ---
@st.cache_resource
def load_models():
    try:
        cat_model = joblib.load('best_category_model.pkl')
        prio_model = joblib.load('best_priority_model.pkl')
        return cat_model, prio_model
    except FileNotFoundError:
        st.error("⚠️ Model files not found. The classifier will not work. Please ensure .pkl files are in the directory.")
        return None, None

cat_model, prio_model = load_models()

# --- Load Data (Cached) ---
@st.cache_data
def load_data(file):
    try:
        df = pd.read_csv(file)
        # Parse Dates
        if 'Date of Purchase' in df.columns:
            df['Date of Purchase'] = pd.to_datetime(df['Date of Purchase'], errors='coerce')
        
        # Mappings
        type_mapping = {
            'Billing inquiry': 'Billing',
            'Refund request': 'Billing',
            'Cancellation request': 'Account',
            'Product inquiry': 'General Query',
            'Technical issue': 'Technical Issue'
        }
        if 'Ticket Type' in df.columns:
            df['Category'] = df['Ticket Type'].map(type_mapping).fillna(df['Ticket Type'])
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return pd.DataFrame()

# --- Application Header ---
st.title("🎫 Enterprise Support Intelligence")
st.markdown("### 🚀 AI-Driven Insights & Automation")

# --- Sidebar: Upload & Filters ---
st.sidebar.header("📂 Data Source")
uploaded_file = st.sidebar.file_uploader("Upload Ticket Data (CSV)", type=["csv"])

if uploaded_file is not None:
    df_raw = load_data(uploaded_file)
    
    if not df_raw.empty:
        st.sidebar.divider()
        st.sidebar.header("🔍 Global Filters")
        
        # Filters
        products = st.sidebar.multiselect("Filter by Product", options=df_raw['Product Purchased'].unique()) if 'Product Purchased' in df_raw.columns else []
        priorities = st.sidebar.multiselect("Filter by Priority", options=df_raw['Ticket Priority'].unique()) if 'Ticket Priority' in df_raw.columns else []
        statuses = st.sidebar.multiselect("Filter by Status", options=df_raw['Ticket Status'].unique()) if 'Ticket Status' in df_raw.columns else []
        
        # Apply Filters
        df = df_raw.copy()
        if products:
            df = df[df['Product Purchased'].isin(products)]
        if priorities:
            df = df[df['Ticket Priority'].isin(priorities)]
        if statuses:
            df = df[df['Ticket Status'].isin(statuses)]
            
        st.sidebar.markdown(f"**Showing {len(df)} tickets**")
        
        # --- Tabs ---
        tab_analytics, tab_classify, tab_batch = st.tabs([
            "📊 **Analytics Dashboard**", 
            "🤖 **Smart Classifier**", 
            "📂 **Batch Processing**"
        ])

        # ==========================
        # TAB 1: ANALYTICS DASHBOARD
        # ==========================
        with tab_analytics:
            # KPIS
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Tickets", f"{len(df):,}")
            
            crit_count = len(df[df['Ticket Priority'] == 'Critical']) if 'Ticket Priority' in df.columns else 0
            m2.metric("Critical Alerts", f"{crit_count:,}", delta="Needs Attention" if crit_count > 0 else "All Good", delta_color="inverse")
            
            avg_csat = df['Customer Satisfaction Rating'].mean() if 'Customer Satisfaction Rating' in df.columns else 0
            m3.metric("CSAT Score", f"{avg_csat:.2f} / 5.0")
            
            top_prod = df['Product Purchased'].mode()[0] if 'Product Purchased' in df.columns and not df.empty else "N/A"
            m4.metric("Top Issue Source", str(top_prod))

            st.divider()

            # ROW 1: Trends & Distribution
            c1, c2 = st.columns([2, 1])
            
            with c1:
                st.subheader("📅 Ticket Volume Trends")
                if 'Date of Purchase' in df.columns:
                    # Group by month for trend
                    trend_data = df.set_index('Date of Purchase').resample('M').size()
                    st.line_chart(trend_data)
                else:
                    st.info("No date column available for trends.")

            with c2:
                st.subheader("🚨 Priority Split")
                if 'Ticket Priority' in df.columns:
                    fig, ax = plt.subplots(figsize=(5, 4))
                    sns.countplot(x='Ticket Priority', data=df, palette='Reds_r', ax=ax)
                    ax.set_ylabel("")
                    st.pyplot(fig)
            
            st.divider()
            
            # ROW 2: Word Cloud & Categories
            c3, c4 = st.columns([1, 1])
            
            with c3:
                st.subheader("☁️ Issue Word Cloud")
                if 'Ticket Description' in df.columns:
                    text_blob = " ".join(df['Ticket Description'].astype(str))
                    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text_blob)
                    fig_wc, ax_wc = plt.subplots()
                    ax_wc.imshow(wordcloud, interpolation='bilinear')
                    ax_wc.axis('off')
                    st.pyplot(fig_wc)
                    
            with c4:
                st.subheader("📦 Category Breakdown")
                if 'Category' in df.columns:
                    fig_cat, ax_cat = plt.subplots()
                    df['Category'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax_cat, colors=sns.color_palette('pastel'))
                    ax_cat.set_ylabel("")
                    st.pyplot(fig_cat)

        # ==========================
        # TAB 2: SMART CLASSIFIER
        # ==========================
        with tab_classify:
            st.markdown("#### 🔍 Real-time Triage & Agent Assistance")
            col_l, col_r = st.columns([1, 1])
            
            with col_l:
                with st.form("single_predict"):
                    ticket_text = st.text_area("Enter New Ticket Text", height=150)
                    submit_single = st.form_submit_button("Analyze Ticket")
            
            with col_r:
                if submit_single and ticket_text:
                    if cat_model and prio_model:
                        clean = preprocess_text(ticket_text)
                        pred_cat = cat_model.predict([clean])[0]
                        pred_prio = prio_model.predict([clean])[0]
                        conf = max(cat_model.predict_proba([clean])[0])
                        
                        st.success(f"**Predicted Category:** {pred_cat}")
                        st.info(f"**Predicted Priority:** {pred_prio}")
                        st.caption(f"AI Confidence: {conf:.1%}")
                        
                        # Smart Response Template
                        st.markdown("---")
                        st.subheader("🤖 Suggested Response")
                        
                        templates = {
                            "Billing": f"Dear Customer,\n\nWe sort that you are facing a billing issue regarding '{pred_cat}'. Our finance team is reviewing your transaction. Please allow 24-48 hours for adjustment.\n\nBest,\nSupport Team",
                            "Technical Issue": f"Hello,\n\nWe understand you have a technical problem. Please try restarting the device and checking for firmware updates. If the issue persists, reply with your logs.\n\nThanks,\nTech Support",
                            "Account": f"Hi there,\n\nWe received your request regarding your account. For security, please verify your email address so we can proceed with the changes.\n\nSecurely,\nAccount Safety Team"
                        }
                        template = templates.get(pred_cat, "Dear Customer,\n\nWe have received your ticket and will respond shortly.\n\nRegards,\nSupport")
                        st.text_area("Copy this response:", value=template, height=150)
                    else:
                        st.error("Models not loaded.")

        # ==========================
        # TAB 3: BATCH PROCESSING
        # ==========================
        with tab_batch:
            st.subheader("⚡ Bulk Ticket Processing")
            st.markdown("Upload a CSV file with a `Ticket Text` or `Description` column to classify thousands of tickets at once.")
            
            batch_file = st.file_uploader("Upload Unlabeled Data", type=["csv"], key="batch")
            
            if batch_file:
                df_batch = pd.read_csv(batch_file)
                st.write("Preview:", df_batch.head())
                
                # Column selection
                text_col = st.selectbox("Select Text Column for Classification", df_batch.columns)
                
                if st.button("Run Batch Classification"):
                    if cat_model and prio_model:
                        with st.spinner("Processing..."):
                            # Vectorized preprocessing would be faster but apply is safe
                            df_batch['Cleaned_Text'] = df_batch[text_col].apply(preprocess_text)
                            df_batch['Predicted_Category'] = cat_model.predict(df_batch['Cleaned_Text'])
                            df_batch['Predicted_Priority'] = prio_model.predict(df_batch['Cleaned_Text'])
                            
                            st.success("✅ Classification Complete!")
                            st.dataframe(df_batch[[text_col, 'Predicted_Category', 'Predicted_Priority']].head())
                            
                            # Download
                            csv = df_batch.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                "📥 Download Results CSV",
                                csv,
                                "classified_tickets.csv",
                                "text/csv"
                            )
                    else:
                        st.error("Models missing.")

else:
    # Landing Page
    st.info("👋 Please upload a dataset to begin.")
    st.markdown("""
        ### Feature Highlights:
        - **Interactive Dashboard**: Filter by Product, Priority, Status.
        - **Trend Analysis**: Visualize volumes over time.
        - **Text Mining**: See common keywords in ticket descriptions.
        - **Batch AI**: Classify bulk datasets instantly.
    """)



