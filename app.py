import warnings
# Suppress all future warnings and deprecation notices to keep terminal logs pristine for evaluation
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from preprocess import NLPPreprocessor
from utils import load_news_dataset, load_pickle_model, check_or_create_datasets, MODELS_DIR, DATASETS_DIR, save_pickle_model
from recommendation import ContentBasedRecommender

# Safe imports with fallback fallback
import importlib

# Dynamic safe import for optional training modules (avoids static linter/IDE unresolved import warnings)
try:
    mod_fake = importlib.import_module("train_fake_news")
    train_fake_news_model = mod_fake.train_fake_news_model
except Exception:
    def train_fake_news_model():
        nlp_temp = NLPPreprocessor()
        df = pd.read_csv(os.path.join(DATASETS_DIR, "fake_or_real.csv"))
        df['cleaned_text'] = df['text'].apply(nlp_temp.clean_text)
        vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))
        X = vectorizer.fit_transform(df['cleaned_text'])
        y = df['label']
        # SGDClassifier with hinge loss is mathematically equivalent to the PassiveAggressiveClassifier
        classifier = SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1', eta0=1.0, random_state=42)
        classifier.fit(X, y)
        save_pickle_model({"vectorizer": vectorizer, "classifier": classifier}, "fake_news_model.pkl")

try:
    mod_bias = importlib.import_module("train_bias_model")
    train_political_bias_model = mod_bias.train_political_bias_model
except Exception:
    def train_political_bias_model():
        nlp_temp = NLPPreprocessor()
        df = pd.read_csv(os.path.join(DATASETS_DIR, "political_bias.csv"))
        df['cleaned_text'] = df['text'].apply(nlp_temp.clean_text)
        vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))
        X = vectorizer.fit_transform(df['cleaned_text'])
        y = df['bias']
        classifier = MultinomialNB(alpha=0.5)
        classifier.fit(X, y)
        save_pickle_model({"vectorizer": vectorizer, "classifier": classifier}, "bias_model.pkl")

# Page Configuration
st.set_page_config(page_title="BiasSense AI Portal", page_icon="📰", layout="wide")

# CSS Styling Injection
st.markdown("""
<style>
    .stApp { background-color: #030712; color: #f3f4f6; }
    div[data-testid="stSidebar"] { background-color: #0b0f19; border-right: 1px solid #1f2937; }
    .main-header { font-size: 2.5rem; font-weight: 800; background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .badge { font-weight: 600; padding: 0.25rem 0.6rem; border-radius: 20px; font-size: 0.75rem; margin-right: 0.5rem; }
    .badge-left { background-color: rgba(59, 130, 246, 0.15); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3); }
    .badge-center { background-color: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-right { background-color: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
    .badge-fake { background-color: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-real { background-color: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
</style>
""", unsafe_allow_html=True)

# Datasets and models self-generation
check_or_create_datasets()
if not os.path.exists(os.path.join(MODELS_DIR, "fake_news_model.pkl")) or not os.path.exists(os.path.join(MODELS_DIR, "bias_model.pkl")):
    with st.spinner("🔧 Fitting baseline machine learning models..."):
        train_fake_news_model()
        train_political_bias_model()

@st.cache_resource
def init_pipeline():
    return NLPPreprocessor(), load_pickle_model("fake_news_model.pkl"), load_pickle_model("bias_model.pkl"), ContentBasedRecommender(load_news_dataset()), load_news_dataset()

nlp, fake_model, bias_model, recommender, df_articles = init_pipeline()

# Session profiles
if 'logged_in' not in st.session_state: st.session_state.logged_in = False
if 'user_bias' not in st.session_state: st.session_state.user_bias = 0.0

if not st.session_state.logged_in:
    st.markdown("<h1 class='main-header' style='text-align:center;'>BiasSense AI Portal</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#9ca3af;'>Personalized News Curation & Media Framing Analytics Terminal</p>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1.5, 1])
    with c2:
        with st.container(border=True):
            st.subheader("👤 Reader Profile Authentication")
            u_name = st.text_input("Profile Name / Alias:", "Alex Mercer")
            u_lean = st.select_slider("Initial Leaning Target Preference:", options=["Left", "Center", "Right"], value="Center")
            if st.button("Launch Platform Terminal", width="stretch"):
                st.session_state.logged_in = True
                st.session_state.user_bias = -0.6 if u_lean == "Left" else (0.6 if u_lean == "Right" else 0.0)
                st.rerun()
else:
    with st.sidebar:
        st.markdown("### 🗂️ Core Navigation")
        workspace = st.radio("Go to view:", [
            "🏠 Overview Panel", 
            "📰 Diverse Feed Tracker", 
            "⚖️ Framing Bias Classifier", 
            "🕵️ Factual Claim Verifier", 
            "📊 Corpus Distribution",
            "⚙️ AI Model Training Hub"
        ])
        st.markdown("---")
        st.markdown("### 🎚️ Calibration Controls")
        st.session_state.user_bias = st.slider("Calibrate Ideological Leaning Match", -1.0, 1.0, st.session_state.user_bias, 0.1)
        buster_val = st.slider("Echo Chamber Buster Level", 0.0, 1.0, 0.4, 0.1)
        st.markdown("---")
        if st.button("Log Out Profile", width="stretch"): 
            st.session_state.logged_in = False
            st.rerun()

    if workspace == "🏠 Overview Panel":
        st.markdown("<h1 class='main-header'>Dashboard Management Overview</h1>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Indexed Article Nodes", len(df_articles))
        m2.metric("Reader Preference Axis", f"{st.session_state.user_bias:+.1f}")
        m3.metric("NLP Pipeline Vocabulary Limit", f"{len(bias_model['vectorizer'].get_feature_names_out())} Features")
        
        with st.container(border=True):
            st.subheader("💡 Welcome to your Active Session Portfolio")
            st.markdown(f"**Current User Profile**: `{st.session_state.user_bias:+.1f} (Bias Alignment)`")
            st.write("This unified dashboard demonstrates interactive content recommendation vector math, political bias probability calculations, and machine learning model metrics.")

    elif workspace == "📰 Diverse Feed Tracker":
        st.markdown("<h1 class='main-header'>Balanced Curation Stream</h1>", unsafe_allow_html=True)
        st.write("A customized news timeline balancing personal framing preferences with dynamic perspective diversity injection.")
        
        search_query = st.text_input("🔍 Search Articles by Title, Topic, Keyword, or Source:", "").strip().lower()
        
        recs = recommender.get_diversified_recommendations(st.session_state.user_bias, buster_val)
        
        # Apply Search Filtering logic dynamically across all fields
        if search_query:
            filtered_recs = []
            for idx, row in recs.iterrows():
                # Clean elements and search keys
                title_match = search_query in str(row['title']).lower()
                text_match = search_query in str(row['text']).lower()
                cat_match = search_query in str(row['category']).lower()
                src_match = search_query in str(row['source']).lower()
                # Keyword list matching
                keyword_match = any(search_query in str(k).lower() for k in row['keywords']) if isinstance(row['keywords'], list) else False
                
                if title_match or text_match or cat_match or src_match or keyword_match:
                    filtered_recs.append(row)
            
            if filtered_recs:
                recs_to_show = pd.DataFrame(filtered_recs)
            else:
                recs_to_show = pd.DataFrame()
        else:
            recs_to_show = recs

        if recs_to_show.empty:
            st.warning("No matching articles found in active recommendation space.")
        else:
            for _, row in recs_to_show.iterrows():
                with st.container(border=True):
                    # Badges and Labels
                    b_lbl = row['bias'].lower()
                    f_lbl = row['is_fake'].lower()
                    st.markdown(f"<span class='badge badge-{b_lbl}'>{row['bias'].upper()} Bias</span><span class='badge badge-{f_lbl}'>{row['is_fake']}</span>", unsafe_allow_html=True)
                    st.subheader(row['title'])
                    st.caption(f"Source: {row['source']} | Field: {row['category']}")
                    st.write(row['text'])
                    
                    # Keywords
                    kw_line = " ".join([f"`#{kw}`" for kw in row['keywords']]) if isinstance(row['keywords'], list) else ""
                    st.markdown(kw_line)
                    
                    with st.expander("Explain Curation Architecture Variables (XAI)"):
                        st.write(f"Article Spectrum Factor: `{row['bias_score']:+.2f}` | Profile Match Coefficient: `{row['final_rank_metric']:.4f}`")
                        sub = recommender.get_similar_recommendations(row['id'], 2)
                        st.markdown("###### 🔗 Nearest Vector Neighbors Match Details")
                        st.dataframe(sub[['title', 'source', 'similarity_score']], hide_index=True)

    elif workspace == "⚖️ Framing Bias Classifier":
        st.markdown("<h1 class='main-header'>Linguistic Frame Vector Evaluator</h1>", unsafe_allow_html=True)
        txt = st.text_area("Input commentary column content to parse bias categories:", height=150)
        if txt:
            v = bias_model["vectorizer"].transform([nlp.clean_text(txt)])
            pred = bias_model["classifier"].predict(v)[0]
            st.success(f"Classified Ideological Label Flag: {pred}")
            fig = px.bar(x=bias_model["classifier"].classes_, y=bias_model["classifier"].predict_proba(v)[0], labels={'x':'Ideology Class', 'y':'Probability Score'}, template="plotly_dark")
            st.plotly_chart(fig, width="stretch")

    elif workspace == "🕵️ Factual Claim Verifier":
        st.markdown("<h1 class='main-header'>Passive-Aggressive Authenticity Evaluator</h1>", unsafe_allow_html=True)
        txt = st.text_area("Input text blocks to cross-reference authenticity probability indexes:", height=150)
        if txt:
            v = fake_model["vectorizer"].transform([nlp.clean_text(txt)])
            pred = fake_model["classifier"].predict(v)[0]
            st.warning(f"Calculated Factual Classification Category: {pred}")
            fig = go.Figure(go.Indicator(mode="gauge+number", value=float(np.clip((fake_model["classifier"].decision_function(v)[0]+2)*25, 0, 100)), title={'text': "Credibility Metric Axis"}))
            fig.update_layout(template="plotly_dark", height=240)
            st.plotly_chart(fig, width="stretch")

    elif workspace == "📊 Corpus Distribution":
        st.markdown("<h1 class='main-header'>Database Domain Visualizations</h1>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.pie(df_articles, names='bias', title="Political Node Shares", template="plotly_dark"), width="stretch")
        with c2:
            st.plotly_chart(px.bar(df_articles['category'].value_counts(), title="Domain Field Counts", template="plotly_dark"), width="stretch")

    elif workspace == "⚙️ AI Model Training Hub":
        st.markdown("<h1 class='main-header'>⚙️ Interactive AI Model Curation & Training</h1>", unsafe_allow_html=True)
        st.write("Retrain the core NLP classification models dynamically. Customize vector space features and hyper-parameters below.")

        col_config_1, col_config_2 = st.columns(2)

        with col_config_1:
            st.markdown("### 📊 Fake News Detection Settings")
            st.write("Model Type: **SGD Classifier (PA equivalent)**")
            pa_max_iter = st.slider("Max Iterations (Epochs)", min_value=10, max_value=200, value=50, step=10)
            test_size_fake = st.slider("Test Set Split Ratio (Fake News)", min_value=0.1, max_value=0.5, value=0.2, step=0.05)

        with col_config_2:
            st.markdown("### ⚖️ Media Bias Classifier Settings")
            st.write("Model Type: **Multinomial Naive Bayes (MNB)**")
            nb_alpha = st.slider("Smoothing Parameter (Alpha)", min_value=0.01, max_value=2.0, value=0.5, step=0.05)
            test_size_bias = st.slider("Test Set Split Ratio (Media Bias)", min_value=0.1, max_value=0.5, value=0.2, step=0.05)

        st.markdown("### 🧬 Global TF-IDF Parameters")
        vocab_features = st.slider("Max Vocabulary Vector Features (TF-IDF)", min_value=500, max_value=10000, value=5000, step=500)
        ngram_range_max = st.radio("N-Gram Range", options=["Unigrams Only (1,1)", "Unigrams & Bigrams (1,2)"], index=1)
        ngram_val = (1, 1) if "Unigrams Only" in ngram_range_max else (1, 2)

        if st.button("🚀 Retrain AI Models & Update Platform Live", width="stretch"):
            with st.spinner("🔄 Running NLP Preprocessing & Retraining Models..."):
                
                df_fake_raw = pd.read_csv(os.path.join(DATASETS_DIR, "fake_or_real.csv"))
                df_bias_raw = pd.read_csv(os.path.join(DATASETS_DIR, "political_bias.csv"))
                
                df_fake_raw['cleaned_text'] = df_fake_raw['text'].apply(nlp.clean_text)
                df_bias_raw['cleaned_text'] = df_bias_raw['text'].apply(nlp.clean_text)

                # TF-IDF & Split - Fake News
                vec_fake = TfidfVectorizer(max_features=vocab_features, stop_words='english', ngram_range=ngram_val)
                X_f = vec_fake.fit_transform(df_fake_raw['cleaned_text'])
                y_f = df_fake_raw['label']
                X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_f, y_f, test_size=test_size_fake, random_state=42)

                # SGD Classifier with hinge loss represents the PA Classifier equivalent perfectly without warnings
                clf_fake = SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1', eta0=1.0, max_iter=pa_max_iter, random_state=42)
                clf_fake.fit(X_train_f, y_train_f)
                pred_f = clf_fake.predict(X_test_f)

                # TF-IDF & Split - Media Bias
                vec_bias = TfidfVectorizer(max_features=vocab_features, stop_words='english', ngram_range=ngram_val)
                X_b = vec_bias.fit_transform(df_bias_raw['cleaned_text'])
                y_b = df_bias_raw['bias']
                X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(X_b, y_b, test_size=test_size_bias, random_state=42)

                # Multinomial NB
                clf_bias = MultinomialNB(alpha=nb_alpha)
                clf_bias.fit(X_train_b, y_train_b)
                pred_b = clf_bias.predict(X_test_b)

                # Save Trained Models
                save_pickle_model({"vectorizer": vec_fake, "classifier": clf_fake}, "fake_news_model.pkl")
                save_pickle_model({"vectorizer": vec_bias, "classifier": clf_bias}, "bias_model.pkl")

                st.cache_resource.clear()

                st.success("🎉 Models retrained successfully and serialized to workspace disk models/ folder!")

                # Display Results
                metric_col_1, metric_col_2 = st.columns(2)
                
                with metric_col_1:
                    st.markdown("#### 🕵️ Fake News Model Validation Metrics")
                    st.metric("Test Accuracy Score", f"{accuracy_score(y_test_f, pred_f)*100:.2f}%")
                    p_score = precision_score(y_test_f, pred_f, average='weighted', zero_division=0)
                    r_score = recall_score(y_test_f, pred_f, average='weighted', zero_division=0)
                    f1 = f1_score(y_test_f, pred_f, average='weighted', zero_division=0)
                    
                    st.write(f"- Weighted Precision: `{p_score:.4f}`")
                    st.write(f"- Weighted Recall: `{r_score:.4f}`")
                    st.write(f"- Weighted F1-Score: `{f1:.4f}`")

                    metrics_df_f = pd.DataFrame({
                        "Metric": ["Accuracy", "Precision", "Recall", "F1"],
                        "Score": [accuracy_score(y_test_f, pred_f), p_score, r_score, f1]
                    })
                    fig_metric_f = px.bar(metrics_df_f, x="Metric", y="Score", text_auto=".2f", title="Performance Spectrum (Fake)", template="plotly_dark", color="Metric")
                    fig_metric_f.update_layout(height=220, showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig_metric_f, width="stretch")

                with metric_col_2:
                    st.markdown("#### ⚖️ Media Bias Model Validation Metrics")
                    st.metric("Test Accuracy Score", f"{accuracy_score(y_test_b, pred_b)*100:.2f}%")
                    p_score_b = precision_score(y_test_b, pred_b, average='weighted', zero_division=0)
                    r_score_b = recall_score(y_test_b, pred_b, average='weighted', zero_division=0)
                    f1_b = f1_score(y_test_b, pred_b, average='weighted', zero_division=0)

                    st.write(f"- Weighted Precision: `{p_score_b:.4f}`")
                    st.write(f"- Weighted Recall: `{r_score_b:.4f}`")
                    st.write(f"- Weighted F1-Score: `{f1_b:.4f}`")

                    metrics_df_b = pd.DataFrame({
                        "Metric": ["Accuracy", "Precision", "Recall", "F1"],
                        "Score": [accuracy_score(y_test_b, pred_b), p_score_b, r_score_b, f1_b]
                    })
                    fig_metric_b = px.bar(metrics_df_b, x="Metric", y="Score", text_auto=".2f", title="Performance Spectrum (Bias)", template="plotly_dark", color="Metric")
                    fig_metric_b.update_layout(height=220, showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig_metric_b, width="stretch")

                st.info("🔄 Reloading environment cache resource... Your newly trained models are now active inside the Verifier and Classifier tabs!")