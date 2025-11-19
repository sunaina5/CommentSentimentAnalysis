import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import torch

from llama_cpp import Llama

st.set_page_config(page_title="Sentiment & Emotion Recommender", layout="wide")

# Sidebar Upload
st.sidebar.title("📂 Upload Your Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])
selected_page = st.sidebar.radio("Navigation", ["📁 Upload & Recommend", "💬 Comment Analyzer"])

# Clean text
def clean_text(text):
    text = re.sub(r'[^\w\s]', '', str(text).lower())
    return text

# Load and preprocess
def load_file(file):
    if file.name.endswith('.csv'):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file, sheet_name=0)

    if 'Comment' not in df.columns:
        st.warning("Uploaded file must contain a 'Comment' column.")
        return None

    df = df.dropna(subset=['Comment'])
    df['Comment_clean'] = df['Comment'].apply(clean_text)
    return df

# Recommend similar comments
def get_recommendations(df, comment_index, emotion_filter=None, top_n=5):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['Comment_clean'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    sim_scores = list(enumerate(cosine_sim[comment_index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_indices = [i for i, _ in sim_scores[1:top_n+1]]
    recommended_df = df.iloc[top_indices]

    if emotion_filter:
        recommended_df = recommended_df[recommended_df['Emotion'].isin(emotion_filter)]

    return recommended_df[['ContentID', 'Node Title', 'Comment', 'Sentiment', 'Emotion', 'EngagementRate(%)']]

# === Emoji Map ===
emoji_map = {
    1: "😀", 2: "😃", 3: "😄", 4: "😁", 5: "😆", 6: "😅", 7: "😂", 8: "🤣", 9: "😊", 10: "😇",
    11: "🙂", 12: "🙃", 13: "😉", 14: "😌", 15: "😍", 16: "🥰", 17: "😘", 18: "😗", 19: "😙", 20: "😚",
    21: "😋", 22: "😛", 23: "😜", 24: "🤪", 25: "😝", 26: "🤑", 27: "🤗", 28: "🤭", 29: "🤫", 30: "🤔",
    31: "🤐", 32: "😐", 33: "😑", 34: "😶", 35: "😏", 36: "😒", 37: "🙄", 38: "😬", 39: "🤥", 40: "😌",
    41: "😔", 42: "😪", 43: "🤤", 44: "😴", 45: "😷", 46: "🤒", 47: "🤕", 48: "🤢", 49: "🤮", 50: "🤧",
    51: "🥵", 52: "🥶", 53: "🥴", 54: "😵", 55: "🤯", 56: "🤠", 57: "🥳", 58: "😎", 59: "🤓", 60: "🧐",
    61: "😕", 62: "😟", 63: "🙁", 64: "☹️", 65: "😮", 66: "😯", 67: "😲", 68: "😳", 69: "🥺", 70: "😦",
    71: "😧", 72: "😨", 73: "😰", 74: "😥", 75: "😢", 76: "😭", 77: "😱", 78: "😖", 79: "😣", 80: "😞",
    81: "😓", 82: "😩", 83: "😫", 84: "🥱", 85: "😤", 86: "😡", 87: "😠", 88: "🤬", 89: "😈", 90: "👿",
    91: "💀", 92: "☠️", 93: "💩", 94: "🤡", 95: "👹", 96: "👺", 97: "👻", 98: "👽", 99: "👾", 100: "🤖",
    101: "🎃", 102: "😺", 103: "😸", 104: "😹", 105: "😻", 106: "😼", 107: "😽", 108: "🙀", 109: "😿", 110: "😾"
}





@st.cache_resource
def load_emotion_model():
    tok = AutoTokenizer.from_pretrained("monologg/bert-base-cased-goemotions-original")
    model = AutoModelForSequenceClassification.from_pretrained("monologg/bert-base-cased-goemotions-original")
    model.eval()
    return tok, model

@st.cache_resource
def load_fine_sentiment_model():
    tok = AutoTokenizer.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
    model = AutoModelForSequenceClassification.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
    model.eval()
    return tok, model


@st.cache_resource
def load_llm():
    return Llama(
        model_path="CapybaraHermes-2.5-Mistral-7B.Q4_K_M.gguf",  # Update this to your actual path
        n_ctx=2048,
        n_threads=6  # Adjust depending on your CPU
    )





#sent_tok, sent_model = load_sentiment_model()
emo_tok, emo_model = load_emotion_model()
fine_sent_tok, fine_sent_model = load_fine_sentiment_model()
llm = load_llm()

# === Prediction Functions ===
def predict_sentiment(text):
    inputs = fine_sent_tok(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = fine_sent_model(**inputs).logits
        probs = F.softmax(logits, dim=1)

    star_rating = torch.argmax(probs).item() + 1

    # Fine-grained sentiment labels
    star_sentiment_map = {
        1: "Very Negative",
        2: "Negative",
        3: "Neutral",
        4: "Positive",
        5: "Very Positive"
    }

    return star_sentiment_map[star_rating]



def predict_fine_sentiment(text):
    inputs = fine_sent_tok(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        output = fine_sent_model(**inputs)
    scores = F.softmax(output.logits, dim=1)
    star_rating = torch.argmax(scores).item() + 1  # 1 to 5

    # Return stars as emojis (⭐ for filled, ☆ for empty)
    stars = "⭐" * star_rating + "☆" * (5 - star_rating)
    return stars  # e.g., ⭐☆☆☆☆



def predict_emotion(text, threshold=0.05):
    inputs = emo_tok(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = emo_model(**inputs).logits
        probs = torch.sigmoid(logits)  # multi-label = sigmoid, not softmax

    # Get emotion labels from config
    id2label = emo_model.config.id2label

    # Collect emotions above threshold
    emotion_scores = [(id2label[i], score.item()) for i, score in enumerate(probs[0]) if score > threshold]

    # Sort by score descending
    emotion_scores.sort(key=lambda x: x[1], reverse=True)

    return emotion_scores




def generate_ai_suggestion(comment, sentiment,fine_sentiment, emotion, engagement, emojis):
    emoji_text = " ".join([emoji_map[e] for e in emojis]) if emojis else "none"
    print(f"Emojis selected: {emoji_text}")  # Debugging line
    print(f"Comment: {comment}")  # Debugging line
    print(f"Sentiment: {sentiment}")  # Debugging line
    print(f"Fine-grained Sentiment: {fine_sentiment}")  # New line
    print(f"Emotion: {emotion}")  # Debugging line
    print(f"Engagement: {engagement}")  # Debugging line
    prompt = (
        f"User wrote: \"{comment}\"\n"
        f"Sentiment: {sentiment}\n"
        f"Fine-Grained Sentiment: {fine_sentiment}\n"  # New line
        f"Emotion: {emotion}\n"
        f"Engagement: {engagement}%\n"
        f"Selected emojis: {emoji_text}\n\n"
        f"You're an expert to analyze user experience based on given data and accordig to that you've to recommend how content creater can improve their content according to the user given data.\n"
        f"Please provide a concise, actionable suggestion to improve emotional impact and engagement.\n"
       
    )
    prompt = prompt[:2000] if len(prompt) > 2000 else prompt

    result = llm(
    prompt,
    max_tokens=400,
    temperature=0.7,
    stop=["</s>"]
)
    suggestion = result["choices"][0]["text"].strip()


   
    return suggestion


def display_emotions(emotion_scores):
            emoji_map = {
                "joy": "😊", "sadness": "😢", "anger": "😠", "surprise": "😲", "fear": "😨", 
                "love": "❤️", "disgust": "🤢", "neutral": "😐", "curiosity": "🧐", "amusement": "😄",
                "gratitude": "🙏", "approval": "👍", "disapproval": "👎", "confusion": "😕"
            }

            rows = []
            for label, score in emotion_scores:
                emoji = emoji_map.get(label, "🎭")
                bar_width = int(score * 100)  # Percentage width
                rows.append(
                    f"""
                    <div style='margin-bottom: 6px;'>
                        <strong>{emoji} {label.title()}</strong>
                        <div style='background-color:#f0f2f6; border-radius:5px; height:18px; width:100%;'>
                            <div style='background-color:#ff4b4b; width:{bar_width}%; height:100%; border-radius:5px; text-align:right; padding-right:6px; color:white; font-size:12px; line-height:18px;'>{score:.1%}</div>
                        </div>
                    </div>
                    """
                )
            st.markdown("### 🎭 Emotion Analysis", unsafe_allow_html=True)
            st.markdown("".join(rows), unsafe_allow_html=True)







# Main logic
# === Page 1: Upload and Recommend ===
if selected_page == "📁 Upload & Recommend":
 if uploaded_file:
    df = load_file(uploaded_file)
    

    if df is not None:
        st.success("✅ File loaded successfully!")

        st.subheader("📋 Data Preview")
        st.dataframe(df.head())

        st.subheader("📝 Select a Comment for Recommendation")
        selected_comment = st.selectbox("Choose a comment", df['Comment'].tolist())
        selected_index = df[df['Comment'] == selected_comment].index[0]

        st.subheader("🎭 Optional: Filter by Emotion")
        emotion_options = df['Emotion'].dropna().unique().tolist()
        selected_emotions = st.multiselect("Filter recommendations by emotion", options=emotion_options)

        st.markdown("### 🔁 Recommended Content")
        recommended = get_recommendations(df, selected_index, emotion_filter=selected_emotions)
        st.dataframe(recommended)

        # Download CSV
        csv = recommended.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Recommendations as CSV", csv, "recommendations.csv", "text/csv")

        # Visualization
        st.subheader("📊 Sentiment vs Engagement")
        if 'EngagementRate(%)' in df.columns and 'Sentiment' in df.columns:
            fig = px.box(df, x="Sentiment", y="EngagementRate(%)", color="Sentiment", title="Engagement by Sentiment")
            st.plotly_chart(fig)
        else:
            st.info("Sentiment and EngagementRate(%) columns required for plotting.")

        st.subheader("☁️ Word Cloud by Sentiment or Emotion")

        col1, col2 = st.columns(2)

        with col1:
            selected_sentiment = st.selectbox("Select Sentiment", options=df['Sentiment'].dropna().unique())

        with col2:
            selected_emotion = st.selectbox("Select Emotion", options=df['Emotion'].dropna().unique())

        # Filter by selected sentiment or emotion
        filtered_text_sentiment = ' '.join(df[df['Sentiment'] == selected_sentiment]['Comment_clean'])
        filtered_text_emotion = ' '.join(df[df['Emotion'] == selected_emotion]['Comment_clean'])

        # Generate word clouds
        wc_sentiment = WordCloud(width=800, height=400, background_color='white').generate(filtered_text_sentiment)
        wc_emotion = WordCloud(width=800, height=400, background_color='white').generate(filtered_text_emotion)

        # Display side-by-side
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"**Word Cloud for Sentiment: {selected_sentiment}**")
            fig1, ax1 = plt.subplots()
            ax1.imshow(wc_sentiment, interpolation='bilinear')
            ax1.axis('off')
            st.pyplot(fig1)

        with col2:
            st.markdown(f"**Word Cloud for Emotion: {selected_emotion}**")
            fig2, ax2 = plt.subplots()
            ax2.imshow(wc_emotion, interpolation='bilinear')
            ax2.axis('off')
            st.pyplot(fig2)

 else:
    st.info("Upload a CSV or Excel file with a 'Comment' column to begin.")

# === Page 2: Comment Analyzer ===
elif selected_page == "💬 Comment Analyzer":
    st.subheader("💬 Analyze a New Comment")

    comment = st.text_area("Enter your comment:")
    engagement = st.slider("Engagement level (%)", 0, 100, 50)
    emoji_input = st.multiselect("Select emojis that reflect your feeling", options=list(emoji_map.keys()), format_func=lambda x: emoji_map[x])

    if st.button("🔍 Analyze"):
        with st.spinner("Analyzing..."):
            sentiment = predict_sentiment(comment.join([emoji_map[e] for e in emoji_input]))
            emotion = predict_emotion(comment.join([emoji_map[e] for e in emoji_input]))
            fine_sent = predict_fine_sentiment(comment.join([emoji_map[e] for e in emoji_input])) # New line
            suggestion = generate_ai_suggestion(comment, sentiment,fine_sent,emotion, engagement, emoji_input)

        st.markdown(f"### 🧠 Sentiment: **{sentiment}**")
        st.markdown(f"### 🌟 Estimated Star Rating: **{fine_sent}**")  # New line
        
        
        display_emotions(emotion)
        
            
        if emoji_input:
            st.markdown(f"### 😶‍🌫️ Emoji Mood: {' '.join([emoji_map[e] for e in emoji_input])}")
        st.markdown("### ✨ AI Suggestion:")
        st.success(suggestion)

        