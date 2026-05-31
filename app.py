import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --------------------------------------------------

# Page Configuration
st.set_page_config(
page_title="LSTM Next Word Predictor",
page_icon="🧠",
layout="centered"
)

# --------------------------------------------------

# Load Model and Tokenizer (Cached)
@st.cache_resource
def load_lstm_model():
    return load_model("lstm_rnn_next_word_model.h5")

@st.cache_resource
def load_tokenizer():
    with open("tokenizer.pickle", "rb") as handle:
        return pickle.load(handle)

model = load_lstm_model()
tokenizer = load_tokenizer()

# Create reverse lookup dictionary once
index_word = {v: k for k, v in tokenizer.word_index.items()}

# --------------------------------------------------

# Prediction Function
def predict_next_word(text):
    """
    Predict the next word for a given text sequence.
    """
    max_sequence_len = model.input_shape[1] + 1
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) == 0:
        return "Unknown"

    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding="pre"
    )

    prediction = model.predict(token_list, verbose=0)
    predicted_index = np.argmax(prediction, axis=1)[0]

    return index_word.get(predicted_index, "Unknown")

# --------------------------------------------------

# Sidebar
st.sidebar.title("📖 About")

st.sidebar.info(
"""
This application predicts the next word in a sentence using a trained LSTM model.

```
**Tech Stack**
- TensorFlow / Keras
- LSTM RNN
- NLP
- Streamlit

**Dataset**
- Shakespeare Text Dataset
"""

)

# --------------------------------------------------

# Main UI
st.title("🧠 LSTM Next Word Prediction")

st.markdown(
"""
Enter a sequence of words and let the trained LSTM model predict the next word.
"""
)

# Example section
with st.expander("Example Inputs"):
    st.write("To be or not to be")
    st.write("The king shall")
    st.write("Romeo and Juliet")
    st.write("The cat is sitting on the")

# User Input
input_text = st.text_input(
"Enter Text",
placeholder="Type a sentence..."
)

# Predict Button
if st.button("Predict Next Word"):
    if not input_text.strip():
        st.warning("Please enter a sentence.")
    else:
        with st.spinner("Predicting next word..."):
            next_word = predict_next_word(input_text)
            st.success(f"Predicted Next Word: **{next_word}**")
            st.markdown("### Complete Sentence")
            st.info(f"{input_text} **{next_word}**")

# Footer
st.markdown("---")
st.caption("Built with TensorFlow, Keras, LSTM and Streamlit")