import json
import os
import pickle
import streamlit as st

from extract_features import extract_features
from train_model import train_and_save_model

MODEL_PATH = 'model.pkl'
METRICS_PATH = 'metrics.json'
DATASET_PATH = 'phishing_dataset.csv'


def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)

    model, metrics = train_and_save_model(DATASET_PATH, MODEL_PATH, METRICS_PATH)
    return model


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def initialize_state():
    if 'page' not in st.session_state:
        st.session_state.page = 'check'
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'last_result' not in st.session_state:
        st.session_state.last_result = None


def predict(url, model):
    try:
        features = extract_features(url)
        prediction = model.predict([features])[0]
        probability = None
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba([features])[0][prediction]
        label = 'Phishing' if prediction == 1 else 'Safe'
        return {
            'url': url,
            'prediction': label,
            'probability': round(float(probability), 3) if probability is not None else None,
            'features': features,
        }
    except Exception as e:
        return {'error': str(e)}


def render_check_page(model):
    st.title('🔍 Phishing URL Detector')
    st.markdown("""
    <style>
    .main {background-color: #f0f2f6;}
    .stButton>button {background-color: #4CAF50; color: white; border-radius: 5px;}
    .stTextInput>div>div>input {border-radius: 5px;}
    </style>
    """, unsafe_allow_html=True)

    st.write('Enter a URL below and click **Check URL** to detect if it is likely phishing.')

    col1, col2 = st.columns([3, 1])
    with col1:
        url = st.text_input('URL to check', value='https://example.com', key='url_input')
    with col2:
        check_button = st.button('🔍 Check URL', use_container_width=True)

    if check_button:
        if not url.strip():
            st.error('⚠️ Please enter a valid URL before checking.')
            return

        with st.spinner('Analyzing URL...'):
            result = predict(url, model)
            if 'error' in result:
                st.error(f"Error: {result['error']}")
                return

        st.session_state.last_result = result
        st.session_state.history.append(result)
        st.session_state.page = 'result'
        st.rerun()

    metrics = load_metrics()
    if metrics:
        st.markdown('---')
        st.subheader('📊 Model Performance')
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.3f}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.3f}")
        with col4:
            st.metric("F1 Score", f"{metrics['f1_score']:.3f}")
        st.write(f"Trained on {metrics.get('sample_dataset_rows', 'unknown')} URLs")


def render_result_page():
    st.title('📋 Check Result')
    st.markdown("""
    <style>
    .stSuccess {background-color: #d4edda; border-color: #c3e6cb;}
    .stInfo {background-color: #d1ecf1; border-color: #bee5eb;}
    </style>
    """, unsafe_allow_html=True)

    if not st.session_state.last_result:
        st.warning('No result available. Please check a URL first.')
        if st.button('⬅️ Go back'):
            st.session_state.page = 'check'
            st.rerun()
        return

    result = st.session_state.last_result
    if result['prediction'] == 'Phishing':
        st.error(f"🚨 Prediction: {result['prediction']}")
    else:
        st.success(f"✅ Prediction: {result['prediction']}")

    if result['probability'] is not None:
        st.info(f"🎯 Model Confidence: {result['probability'] * 100:.1f}%")

    st.markdown('**🔗 URL Checked:**')
    st.code(result['url'], language='text')

    st.markdown('---')
    st.subheader('📜 Check History')
    if st.session_state.history:
        history_df = [
            {
                'URL': item['url'],
                'Prediction': item['prediction'],
                'Confidence': f"{item['probability'] * 100:.1f}%" if item['probability'] is not None else 'N/A'
            } for item in st.session_state.history[::-1]
        ]
        st.dataframe(history_df, use_container_width=True)
    else:
        st.info('No history available yet.')

    col1, col2 = st.columns(2)
    with col1:
        if st.button('🗑️ Clear History'):
            st.session_state.history = []
            st.success('History cleared!')
            st.rerun()
    with col2:
        if st.button('🔄 Check Another URL'):
            st.session_state.page = 'check'
            st.rerun()


def main():
    st.set_page_config(
        page_title='Phishing URL Detector',
        page_icon='🔍',
        layout='wide',
        initial_sidebar_state='collapsed'
    )
    initialize_state()
    model = load_model()

    if st.session_state.page == 'check':
        render_check_page(model)
    else:
        render_result_page()


if __name__ == '__main__':
    main()
