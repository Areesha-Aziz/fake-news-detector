import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import re, warnings, time
warnings.filterwarnings('ignore')

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc,
                             precision_score, recall_score, f1_score)
from collections import Counter

print("=" * 60)
print("   FAKE NEWS DETECTOR — Areesha Aziz | FAST-NUCES")
print("   Dataset: Kaggle Real-World News Articles")
print("=" * 60)

# ─────────────────────────────────────────────
# STEP 1: Load & Merge Real Kaggle Dataset
# ─────────────────────────────────────────────
fake = pd.read_csv('Fake.csv', encoding='utf-8', on_bad_lines='skip')
true = pd.read_csv('True.csv', encoding='utf-8', on_bad_lines='skip')

fake['label'] = 1
true['label'] = 0

# Combine title + text for richer features
fake['content'] = fake['title'] + ' ' + fake['text']
true['content'] = true['title'] + ' ' + true['text']

df = pd.concat([fake[['content','label','subject']],
                true[['content','label','subject']]], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n[1] Dataset loaded successfully!")
print(f"    Total articles : {len(df):,}")
print(f"    Fake news      : {(df.label==1).sum():,}")
print(f"    Real news      : {(df.label==0).sum():,}")

# ─────────────────────────────────────────────
# STEP 2: Text Cleaning
# ─────────────────────────────────────────────
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)   # remove URLs
    text = re.sub(r'[^a-z\s]', '', text)                 # keep only letters
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

print("\n[2] Cleaning text — removing URLs, punctuation, stopwords...")
df['clean'] = df['content'].apply(clean_text)
df['word_count'] = df['clean'].apply(lambda x: len(x.split()))
print(f"    Done! Avg words per article: {df['word_count'].mean():.0f}")

# ─────────────────────────────────────────────
# STEP 3: TF-IDF Vectorization
# ─────────────────────────────────────────────
X = df['clean']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2), min_df=3, sublinear_tf=True)
X_train_v = vectorizer.fit_transform(X_train)
X_test_v  = vectorizer.transform(X_test)

print(f"\n[3] TF-IDF Vectorization complete!")
print(f"    Features extracted : {X_train_v.shape[1]:,}")
print(f"    Train samples      : {X_train_v.shape[0]:,}")
print(f"    Test samples       : {X_test_v.shape[0]:,}")

# ─────────────────────────────────────────────
# STEP 4: Train 3 Models
# ─────────────────────────────────────────────
print("\n[4] Training models...")

models = {
    'Logistic Regression':          LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    'Passive Aggressive Classifier': PassiveAggressiveClassifier(max_iter=1000, random_state=42),
    'Naive Bayes':                   MultinomialNB(alpha=0.1),
}

results = {}
for name, model in models.items():
    t0 = time.time()
    model.fit(X_train_v, y_train)
    preds = model.predict(X_test_v)
    probs = model.predict_proba(X_test_v)[:,1] if hasattr(model, 'predict_proba') else None
    if probs is None:
        scores = model.decision_function(X_test_v)
        probs  = (scores - scores.min()) / (scores.max() - scores.min())
    acc  = accuracy_score(y_test, preds)
    elapsed = time.time() - t0
    results[name] = {
        'model':model,'preds':preds,'probs':probs,'acc':acc,
        'prec':precision_score(y_test,preds),
        'rec' :recall_score(y_test,preds),
        'f1'  :f1_score(y_test,preds),
        'time':elapsed,
    }
    print(f"    {name:<35} Acc={acc*100:.2f}%  F1={f1_score(y_test,preds):.4f}  ({elapsed:.1f}s)")

best_name = max(results, key=lambda k: results[k]['acc'])
best = results[best_name]
print(f"\n    Best model: {best_name} ({best['acc']*100:.2f}%)")
print("\n[5] Classification Report:")
print(classification_report(y_test, best['preds'], target_names=['Real News','Fake News']))

# 5-fold Cross Validation
print("[6] Running 5-Fold Cross Validation on best model...")
cv_scores = cross_val_score(best['model'], X_train_v, y_train, cv=5, scoring='accuracy')
print(f"    CV Scores  : {[f'{s*100:.1f}%' for s in cv_scores]}")
print(f"    CV Mean    : {cv_scores.mean()*100:.2f}%  ±{cv_scores.std()*100:.2f}%")

# ─────────────────────────────────────────────
# STEP 5: Dashboard Visualization
# ─────────────────────────────────────────────
BG    = '#F8F8F7'
PURP  = '#7C3AED'
PINK  = '#EC4899'
TEAL  = '#0D9488'
RED   = '#EF4444'
AMB   = '#F59E0B'
GRAY  = '#9CA3AF'
DARK  = '#1F2937'

GRAD  = [PURP, PINK]
COLS  = [PURP, TEAL, AMB]

fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor(BG)
plt.suptitle(
    'Fake News Detector — Results Dashboard  |  Areesha Aziz  |  FAST-NUCES',
    fontsize=16, fontweight='bold', color=DARK, y=0.98
)

# 1. Dataset Distribution
ax1 = fig.add_subplot(3,3,1)
ax1.set_facecolor(BG)
sizes  = [(df.label==0).sum(), (df.label==1).sum()]
colors = [TEAL, RED]
wedges, texts, auto = ax1.pie(
    sizes, labels=['Real News','Fake News'], colors=colors,
    autopct='%1.1f%%', startangle=90, explode=(0.03,0.03),
    textprops={'fontsize':10}
)
for a in auto: a.set_fontweight('bold'); a.set_color('white')
ax1.set_title('Dataset Distribution', fontweight='bold', color=DARK)

# 2. Model Accuracy
ax2 = fig.add_subplot(3,3,2)
ax2.set_facecolor(BG)
names = list(results.keys())
short = ['LR','PAC','NB']
accs  = [results[n]['acc']*100 for n in names]
bars  = ax2.bar(short, accs, color=COLS, width=0.5, edgecolor='white', linewidth=1.5)
for bar, acc in zip(bars, accs):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             f'{acc:.2f}%', ha='center', fontweight='bold', fontsize=10, color=DARK)
ax2.set_ylim(85, 105)
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Model Accuracy Comparison', fontweight='bold', color=DARK)
ax2.spines[['top','right']].set_visible(False)

# 3. Confusion Matrix
ax3 = fig.add_subplot(3,3,3)
ax3.set_facecolor(BG)
cm = confusion_matrix(y_test, best['preds'])
im = ax3.imshow(cm, cmap='Purples')
for i in range(2):
    for j in range(2):
        ax3.text(j, i, f'{cm[i,j]:,}', ha='center', va='center',
                 fontsize=16, fontweight='bold',
                 color='white' if cm[i,j]>cm.max()/2 else DARK)
ax3.set_xticks([0,1]); ax3.set_yticks([0,1])
ax3.set_xticklabels(['Pred Real','Pred Fake'])
ax3.set_yticklabels(['Actual Real','Actual Fake'])
ax3.set_title(f'Confusion Matrix — {best_name[:2]}', fontweight='bold', color=DARK)

# 4. ROC Curves
ax4 = fig.add_subplot(3,3,4)
ax4.set_facecolor(BG)
for (name, res), col in zip(results.items(), COLS):
    fpr,tpr,_ = roc_curve(y_test, res['probs'])
    a = auc(fpr,tpr)
    ax4.plot(fpr,tpr, color=col, lw=2, label=f'{name[:3]} AUC={a:.3f}')
ax4.plot([0,1],[0,1], color=GRAY, lw=1, linestyle='--', label='Random')
ax4.set_xlabel('False Positive Rate')
ax4.set_ylabel('True Positive Rate')
ax4.set_title('ROC Curves — All Models', fontweight='bold', color=DARK)
ax4.legend(fontsize=8)
ax4.spines[['top','right']].set_visible(False)

# 5. Top Fake Words
ax5 = fig.add_subplot(3,3,5)
ax5.set_facecolor(BG)
fw = ' '.join(df[df.label==1]['clean'].dropna())
fc = Counter(fw.split()).most_common(12)
wf,ff = zip(*fc)
ax5.barh(wf[::-1], ff[::-1], color=RED, edgecolor='white', linewidth=.5)
ax5.set_title('Top Words — Fake News', fontweight='bold', color=RED)
ax5.spines[['top','right']].set_visible(False)
ax5.tick_params(axis='y', labelsize=9)

# 6. Top Real Words
ax6 = fig.add_subplot(3,3,6)
ax6.set_facecolor(BG)
rw = ' '.join(df[df.label==0]['clean'].dropna())
rc = Counter(rw.split()).most_common(12)
wr,fr = zip(*rc)
ax6.barh(wr[::-1], fr[::-1], color=TEAL, edgecolor='white', linewidth=.5)
ax6.set_title('Top Words — Real News', fontweight='bold', color=TEAL)
ax6.spines[['top','right']].set_visible(False)
ax6.tick_params(axis='y', labelsize=9)

# 7. Word Count Distribution
ax7 = fig.add_subplot(3,3,7)
ax7.set_facecolor(BG)
ax7.hist(df[df.label==0]['word_count'].clip(0,500), bins=40, alpha=0.7, color=TEAL, label='Real', edgecolor='white')
ax7.hist(df[df.label==1]['word_count'].clip(0,500), bins=40, alpha=0.7, color=RED,  label='Fake', edgecolor='white')
ax7.set_xlabel('Word Count (clipped at 500)')
ax7.set_ylabel('Number of Articles')
ax7.set_title('Article Length Distribution', fontweight='bold', color=DARK)
ax7.legend()
ax7.spines[['top','right']].set_visible(False)

# 8. Precision / Recall / F1
ax8 = fig.add_subplot(3,3,8)
ax8.set_facecolor(BG)
met_names = ['Precision','Recall','F1-Score']
x = np.arange(3)
w = 0.25
for i,(name,res,col) in enumerate(zip(names,results.values(),COLS)):
    vals = [res['prec'],res['rec'],res['f1']]
    bars = ax8.bar(x+i*w-w, vals, w, color=col, label=name[:3], edgecolor='white')
    for xi,v in zip(x+i*w-w, vals):
        ax8.text(xi, v+0.005, f'{v:.3f}', ha='center', fontsize=7, color=col, fontweight='bold')
ax8.set_xticks(x); ax8.set_xticklabels(met_names)
ax8.set_ylim(0.8,1.08)
ax8.legend(fontsize=8)
ax8.set_title('Precision / Recall / F1', fontweight='bold', color=DARK)
ax8.spines[['top','right']].set_visible(False)

# 9. Live Prediction Demo
ax9 = fig.add_subplot(3,3,9)
ax9.set_facecolor(BG)
ax9.axis('off')
test_headlines = [
    "Federal Reserve raises interest rates to combat inflation",
    "SHOCKING: Government hiding alien contact for decades exposed",
    "Scientists publish findings on new climate patterns in Arctic",
    "Big Pharma suppressing miracle cure that eliminates all cancer",
    "Parliament passes new infrastructure spending bill after debate",
    "BREAKING: Moon landing was filmed in Hollywood studio confirmed",
]
ax9.text(0.5,1.0,'Live Prediction Demo', ha='center', va='top',
         fontsize=11, fontweight='bold', color=DARK, transform=ax9.transAxes)
for idx, headline in enumerate(test_headlines):
    cl   = clean_text(headline)
    vec  = vectorizer.transform([cl])
    pred = best['model'].predict(vec)[0]
    try:
        prob = best['model'].predict_proba(vec)[0]
        conf = max(prob)*100
    except:
        scores = best['model'].decision_function(vec)[0]
        conf   = min(abs(scores)*10+50, 99)
    lbl  = 'FAKE' if pred==1 else 'REAL'
    col  = RED if pred==1 else TEAL
    y_p  = 0.88 - idx*0.145
    short = headline[:46]+'...' if len(headline)>46 else headline
    ax9.text(0.02,y_p, f'"{short}"', ha='left', va='top',
             fontsize=7.5, transform=ax9.transAxes, color='#555')
    ax9.text(0.02,y_p-0.06, f'→ {lbl}  ({conf:.0f}% confidence)',
             ha='left', va='top', fontsize=8.5, fontweight='bold',
             color=col, transform=ax9.transAxes)

plt.tight_layout(rect=[0,0,1,0.96])
plt.savefig('results_dashboard.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("\n[7] Dashboard saved: results_dashboard.png ✅")

# ─────────────────────────────────────────────
# STEP 6: Custom Prediction Function
# ─────────────────────────────────────────────
def predict_news(text):
    cleaned = clean_text(text)
    vec     = vectorizer.transform([cleaned])
    pred    = best['model'].predict(vec)[0]
    try:
        prob = best['model'].predict_proba(vec)[0]
        conf = max(prob)*100
    except:
        scores = best['model'].decision_function(vec)[0]
        conf   = min(abs(scores)*10+50, 99)
    return ('🔴 FAKE NEWS' if pred==1 else '🟢 REAL NEWS'), conf

print("\n" + "="*60)
print("  CUSTOM PREDICTION TEST")
print("="*60)
customs = [
    "Federal Reserve holds interest rates steady amid economic concerns",
    "URGENT: 5G towers confirmed spreading virus, ban them now",
    "University researchers publish findings on new cancer treatment",
    "Whistleblower exposes shocking government cover-up of alien life",
    "City council approves new infrastructure spending plan for 2026",
]
for text in customs:
    result, conf = predict_news(text)
    print(f"\n  Input : {text[:65]}...")
    print(f"  Result: {result}  (confidence: {conf:.1f}%)")

print("\n" + "="*60)
print("  PROJECT COMPLETE!")
print(f"  Best Model   : {best_name}")
print(f"  Accuracy     : {best['acc']*100:.2f}%")
print(f"  CV Mean Acc  : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
print("  Files saved  : results_dashboard.png")
print("="*60)
