# Newsgroup Text Classifier

**Live demo:** [newsgroup-classifier-by-sam.streamlit.app](https://newsgroup-classifier-by-sam.streamlit.app/)

A Streamlit app that sorts text into one of four topics and compares two ways of turning text into features: **word counts** and **TF-IDF**.

Built with Python, scikit-learn, pandas and Streamlit.

## Why compare the two?

Both models use the same classifier and the same training data. Any difference in their predictions therefore comes from how the text is represented.

| Representation | How it works |
|---|---|
| `CountVectorizer` | Counts how often each word appears |
| `TfidfVectorizer` | Also weights words, so those common across many documents count less |

## What the app does

- Classifies any text you paste in
- Shows the probability for each of the four topics
- Runs either model, or both side by side, and tells you whether they agree
- Includes example inputs, one of them deliberately off-topic

## Data

The app uses four categories from the [20 Newsgroups dataset](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset), which scikit-learn downloads on the first run:

| Category | Topic |
|---|---|
| `rec.sport.baseball` | Baseball |
| `sci.med` | Medicine |
| `comp.graphics` | Computer graphics |
| `talk.politics.misc` | Politics |

Headers, footers and quoted replies are removed, so the models learn from what people wrote and not from clues such as email addresses.

## How it works

```
text → remove English stop words → CountVectorizer or TfidfVectorizer → Logistic Regression → topic + probabilities
```

The models are trained once when the app starts, then cached so later predictions are fast.

## Run it locally

```bash
git clone https://github.com/Sam5796/News-Group-Classifier.git
cd News-Group-Classifier
pip install -r requirements.txt
streamlit run app.py
```

Then open `http://localhost:8501`. The first start needs an internet connection to download the dataset.

## Project structure

```
├── app.py             # Streamlit app: training, prediction and model comparison
├── requirements.txt
└── README.md
```

## Limitations

- The app always picks one of the four topics, even for unrelated text. The "Out of domain" example shows this.
- The models look at individual words, not word order or context.
- The app doesn't report accuracy on a test set yet.

## Next steps

- [ ] Report accuracy and F1 for both models on the dataset's test split
- [ ] Add an "unsure" result when the top probability is low
- [ ] Show which words influenced each prediction
- [ ] Compare with sentence embeddings

## Author

**Samarth Naik** · [GitHub](https://github.com/Sam5796)
