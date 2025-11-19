# 🎭 Sentiment & Emotion Recommender

An interactive Streamlit-based app that analyzes user comments, detects **sentiment** and **emotion**, visualizes **engagement trends**, and uses a local **LLM (CapybaraHermes Mistral)** to provide **AI-based suggestions** for improving emotional impact and engagement.

---

## 🚀 Features

* Upload CSV or Excel files with viewer comments.
* Detect **sentiment** (Positive / Neutral / Negative) using `twitter-roberta`.
* Detect **emotion** (joy, sadness, approval, etc.) using `distilbert-emotion`.
* Get **comment recommendations** based on text similarity.
* Use **emojis + engagement score** to get **custom LLM suggestions**.
* WordCloud and visual analytics for **Sentiment vs Engagement**.
* Fully **offline-capable** with `llama-cpp` and `.gguf` LLM.

---

## 📦 Installation

1. **Clone this repo** or download the files:

   ```bash
   git clone https://github.com/your-username/sentiment-emotion-recommender.git
   cd sentiment-emotion-recommender
   ```

2. **Create and activate a virtual environment** (optional but recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

---

## 🔢 Required Models

| Task        | Model & Source                                                                                                              |
| ----------- | --------------------------------------------------------------------------------------------------------------------------- |
| Sentiment   | [`cardiffnlp/twitter-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment)             |
| Emotion     | [`bhadresh-savani/distilbert-base-uncased-emotion`](https://huggingface.co/bhadresh-savani/distilbert-base-uncased-emotion) |
| LLM (Local) | [`CapybaraHermes-2.5-Mistral-7B.Q4_K_M.gguf`](https://huggingface.co/TheBloke/CapybaraHermes-2.5-Mistral-7B-GGUF)           |

📥 **LLM Model Download**:
[🔗 Download from HuggingFace](https://huggingface.co/TheBloke/CapybaraHermes-2.5-Mistral-7B-GGUF)

> Place the downloaded `.gguf` file in your project folder or update the `model_path` in code.

---

## 🧠 LLM Backend (Offline)

This project uses [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) to run the **CapybaraHermes** Mistral model offline:

> Make sure you install the `llama-cpp-python` wheel matching your CPU/GPU capabilities.

Example (CPU only):

```bash
pip install llama-cpp-python --upgrade --no-cache-dir
```

Or for OpenBLAS:

```bash
pip install llama-cpp-python --find-links https://github.com/abetlen/llama-cpp-python/releases
```

---

## ▶️ Running the App

Launch Streamlit:

```bash
streamlit run streamlit_sentiment_recommender.py
```

Then open the app in your browser at:
`http://localhost:8501`

---

## 📁 Input File Format

Your input CSV or Excel file **must contain a `Comment` column**. Additional useful columns (if available):

* `ContentID`
* `Node Title`
* `EngagementRate(%)`
* `Sentiment` *(optional, will be auto-generated)*
* `Emotion` *(optional, will be auto-generated)*

---

## 📸 Screenshots

| Upload + Recommendations          | LLM Suggestions                    |
| --------------------------------- | ---------------------------------- |
| ![Upload](assets/upload_view.png) | ![LLM](assets/llm_suggestions.png) |

---

## ✨ Sample AI Suggestion Prompt

```txt
User wrote: "This made my day!"
Sentiment: Positive
Emotion: joy
Engagement: 76%
Selected emojis: 😀 😍

Suggest improvements or tips to increase emotional impact or engagement.
```

---

## ✅ TODOs

* [ ] Add GPU-accelerated version
* [ ] Support more languages
* [ ] Improve visualization options

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).


