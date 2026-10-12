# 🌴 ArecaSort AI

### *Teaching a machine to sort areca nuts the way a farmer's eyes do.*

**From a farmer's backyard in Karnataka to a trained vision model, built from scratch with a phone camera.**

[![Stars](https://img.shields.io/github/stars/HarshAIverse/ArecaSort-AI?style=for-the-badge&color=10b981)](https://github.com/HarshAIverse/ArecaSort-AI/stargazers)
[![Forks](https://img.shields.io/github/forks/HarshAIverse/ArecaSort-AI?style=for-the-badge&color=10b981)](https://github.com/HarshAIverse/ArecaSort-AI/network)
[![Issues](https://img.shields.io/github/issues/HarshAIverse/ArecaSort-AI?style=for-the-badge&color=10b981)](https://github.com/HarshAIverse/ArecaSort-AI/issues)

*"Smarter Sorting, Better Quality, Zero Manual Intervention."*

![ArecaSort AI](https://github.com/user-attachments/assets/45d34d8e-4ce4-4016-8bdb-deec2ba352ec)

---

## 🧭 Jump to

[The Problem](#-the-problem-nobody-built-a-machine-for) · [The Math](#-the-math-that-started-this) · [How It Works](#-how-it-works) · [Run It](#️-run-it-in-5-steps) · [Dataset](#-a-dataset-that-didnt-exist) · [Build Log](#-the-build-log-everything-that-failed) · [Lessons](#-what-the-failures-taught-me) · [Roadmap](#-roadmap)

---

## 🌾 The Problem Nobody Built a Machine For

In my region, a single household can harvest **200+ quintals** of areca nut (1 quintal = 100 kg). Before it sells well, every nut must be sorted by hand into grades: *1st Chali, 2nd Chali, 3rd Chali, 1st Gotu, 2nd Gotu, Kole* and more.

Peeling was mechanised back in 2008. **Sorting never was.** There is still no AI-based quality sorting machine, and this problem sits in nearly every household across Karnataka. So I built the first piece of one.

![Problem statement](https://github.com/user-attachments/assets/a84089b3-549b-4395-9d45-3acb3f683039)

## 🧮 The Math That Started This

| What | Reality |
|---|---|
| Time to hand-sort **1 quintal** | A full day for a strong, fit farmer |
| Harvest of **200 quintals** | **40+ days** of sorting for one farmer |
| Hired labour | **₹900+/day** plus food, snacks and drinks, and labourers are hard to find |
| Back-of-envelope cost | ~200 labour-days × ₹900 ≈ **₹1,80,000+** (my estimate from the numbers above) |
| Wholesalers | Buy thousands of quintals, often unsorted, and hire hundreds of labourers to sort |

Sorted nuts fetch a better price. Quality sorting is where the money is, and it's also the most tiring and error-prone job in the chain.

![Price chart](https://github.com/user-attachments/assets/7bb863a9-1888-47ca-ba26-2fab39201251)

*Arecanut prices, Yellapur market, Uttara Kannada. Source: [agriplus.in](https://agriplus.in/price/arecanut-betelnut-supari/karnataka/karwar-uttar-kannad/yellapur)*

### What a machine changes

| Human sorting | ArecaSort AI |
|---|---|
| 😵 Exhausting, constant focus | Farmers only supervise |
| 🐢 Days to weeks | Hours to days |
| ❌ Fatigue causes misgrading | Same attention on every nut |

---

## 🔬 How It Works

```mermaid
flowchart LR
    A[📷 Photo of nut] --> B[Remove background<br/>Rembg]
    B --> C[Resize 128x128<br/>Grayscale + Blur]
    C --> D[CLAHE contrast]
    D --> E[Flatten to<br/>16,384 features]
    E --> F[🌳 Decision Tree<br/>entropy]
    F --> G{Grade}
    G --> H[1]
    G --> I[2]
    G --> J[3]
```

**Key objective:** identify the three quality grades of areca nut from a single image, served through a Streamlit app.

### 🎬 Demo

https://github.com/user-attachments/assets/d2e7abeb-9f66-412c-a0fd-67628bf5b25f

https://github.com/user-attachments/assets/23880484-78c3-45e9-84fa-61c84e819cfa

---

## ⚙️ Run It in 5 Steps

```bash
# 1. Clone
git clone https://github.com/HarshAIverse/ArecaSort-AI.git && cd ArecaSort-AI

# 2. Environment (either: venv...)
py -3.12 -m venv areca && source areca/Scripts/activate
#    ...or the one-shot script:
chmod +x setup.sh && ./setup.sh && source areca/bin/activate

# 3. Dependencies (skip if you used setup.sh)
pip install -r required.txt
```

**4. Add your free API keys** (sign up at [newsapi.org](https://newsapi.org/) and [weatherstack.com](https://weatherstack.com/)), then create a `.env` file in the project root:

```env
NEWS_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxx
WEATHER_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxx
```

**5. Launch**

```bash
streamlit run app/app.py
```

⭐ Star and fork the repo if it helps you.

---

## 📸 A Dataset That Didn't Exist

I couldn't find any areca nut image dataset, so I **photographed my own** with a Nothing Phone (2a): three quality grades (1, 2, 3).

📥 [Download on Kaggle](https://www.kaggle.com/datasets/subrahmanya090/arecanut)

  <img src="https://github.com/user-attachments/assets/18195188-d94c-46e6-ab94-24997d598109" width="200">
  <img src="https://github.com/user-attachments/assets/42472d13-a1e1-4f04-9129-676884ef478d" width="200">
  <img src="https://github.com/user-attachments/assets/1ad17f1c-7765-47f2-b0da-89f35342de44" width="200">

### Preprocessing pipeline (v1)

| # | Step | Link |
|---|---|---|
| 1 | Background removal | [Rembg](https://github.com/danielgatis/rembg) |
| 2 | Resize to 128 × 128 | |
| 3 | Grayscale | |
| 4 | Gaussian blur | |
| 5 | CLAHE | [docs](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html) |
| 6 | Sharpening | [guide](https://medium.com/@sajjadhadi/mastering-opencv2-in-15-days-day-3-image-filtering-and-enhancement-ae1095f09aa5) |
| 7 | Canny edge detection | [docs](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html), [impl.](https://github.com/cynicphoenix/Canny-Edge-Detector) |
| 8 | Normalisation | |

  <img src="https://github.com/user-attachments/assets/dffbe152-d99a-4ff2-b5a7-2975b6ece0fc">
  <img src="https://github.com/user-attachments/assets/debada5f-a0c4-4ae4-a1a8-aaaeab5a8d3e" width="200">
  <img src="https://github.com/user-attachments/assets/ee8bed3d-bc90-4d9e-b6d7-905318084191" width="200">
  <img src="https://github.com/user-attachments/assets/e6e07296-2b03-419d-b76e-53263da302d9" width="200">

**After preprocessing:**

  <img src="https://github.com/user-attachments/assets/32f82095-8882-4584-a36b-af3ee7ffaa0c" width="200">
  <img src="https://github.com/user-attachments/assets/d86ecc22-cf83-44eb-9ac5-8e005fd6d2b5" width="200">
  <img src="https://github.com/user-attachments/assets/da59b50d-b5e9-4bb4-86ea-67bc985e82ef" width="200">

Each image became one row of pixels ([`df.py`](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/img-to-df/df.py)), and in [`eda.ipynb`](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/EDA/eda.ipynb) I dropped name columns, added a `grade` label, merged and shuffled. That gave four datasets:

| # | Dataset | Why |
|---|---|---|
| 1 | Original (1582 × 16385). Grade 1: 559, Grade 2: 495, Grade 3: 528 | Baseline |
| 2 | [SMOTE all grades](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/EDA/arecanut-SMOTE.csv) | Balance classes. Grade 3 still not recognised |
| 3 | [SMOTE grade 3 only](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/EDA/arecanut-SMOTE-oversampled-grade3.csv) | Fix grade 3. Grade 2 was always correct |
| 4 | [SMOTE grades 1 and 3](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/EDA/arecanut-SMOTE-oversampled-grade1%263%3D1000.csv) | Leave grade 2 alone |

Split: `test_size=0.2`.

---

## 🧪 The Build Log: Everything That Failed

Most READMEs show only the winner. Here's the full trail, because the failures are the useful part.

| Attempt | Idea | Test acc. | In the real app |
|:-:|---|:-:|---|
| 1 | Plain `DecisionTreeClassifier` | 0.64 | n/a |
| 2 | 5 bagged trees | 0.86 | Everything came out as grade 2 |
| 3 | 10 bags × 1500 samples, `max_depth=50` | 0.88 | Only grade 2 and some grade 1 |
| 4 | Oversampled data2, `entropy`, `max_depth=40`, `min_samples_split=5` | 0.87 | Mostly grade 1 |
| 5 | Weighted `VotingClassifier` over 10 trees | 0.83–0.87 | Same problem |
| 6 | ✅ **Single tree**, `entropy`, `min_samples_split=6`, no depth cap, bag 5 of data3 | **0.89** | Good on grades 1 and 2, **grade 3 → grade 1** |

<details>
<summary><b>🐛 Attempt 2: the bug I'm glad I caught</b></summary>

`create_bagged_data(df, n_bags=5)` used `random_state=42` for every bag, so all five bags were *identical*. That's why cross-validation read exactly 0.77 on each one. Ten genuinely random bags came next.
</details>

<details>
<summary><b>⚖️ Attempt 5: voting experiments in detail</b></summary>

Ten trees (`entropy`, `min_samples_split=6`, `max_depth=40`) with `VotingClassifier(voting='hard', weights=…, n_jobs=-1)`, giving higher weight to the best bags.

| Data | Sample size | Best bag | Voting | Model |
|---|:-:|:-:|:-:|---|
| data2 | 1800 | 0.88 | 0.86 | [`bagging+dtree+voting`](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/models/bagging%2Bdtree%2Bvoting) |
| data1 | 1600 | 0.84 | 0.84 | [`…+data1`](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/models/bagging%2Bdtree%2Bvoting%2Bdata1) |
| original | 1582 | 0.85 | 0.83 | [`…+dataoriginal`](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/models/bagging%2Bdtree%2Bvoting%2Bdataoriginal) |
| data2 | 1700 | 0.87 | 0.83 | [`…+data2`](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/models/bagging%2Bdtree%2Bvoting%2Bdata2) |
| data3 | 2400 | 0.85 | 0.84 | n/a |
| data3 (new weights) | 2400 | 0.88 | 0.87 | [`…+data3`](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/models/bagging%2Bdtree%2Bvoting%2Bdata3) |
| data3, no `max_depth` | 2400 | **0.89** | 0.86 | → trained single tree |

Final model: [`bagging+dtree+voting+data3(bag5)`](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/models/bagging%2Bdtree%2Bvoting%2Bdata3(bag5)).
</details>

![Results](https://github.com/user-attachments/assets/5251e0d4-92a4-4190-bd75-2d0550e30b4b)

---

## 💡 What the Failures Taught Me

> **Great notebook accuracy, bad real-world results, same pattern every time.**

The culprit wasn't the model. It was **my preprocessing**. I should have stopped at CLAHE. Sharpening and Canny edge detection wiped out the features that matter:

| Grade | Real appearance | After over-processing |
|---|---|---|
| **2** | White layer on top, mostly white | Still distinct ✅ |
| **1** | Clean, brown / dark brown | Looks like grade 3 ⚠️ |
| **3** | Similar to 1, plus black, dark black, grey | Looks like grade 1 ⚠️ |

That is exactly why grade 2 was always right and grade 3 collapsed into grade 1. I'm redoing the preprocessing.

---

## 🛣️ Roadmap

- [ ] Redo preprocessing, stopping at CLAHE with colour preserved
- [ ] Add colour features (RGB / HSV) beyond grayscale pixels
- [ ] Split train/test **before** SMOTE and bagging to avoid leakage
- [ ] Try CNN / transfer learning (MobileNet, ResNet)
- [ ] Support all 6+ market grades
- [ ] Camera + conveyor + actuator hardware prototype

---

## 📈 Why It Matters: Market Snapshot

- India's areca nut market: **~USD 0.92B (2024) → USD 1.16B (2029)**, ~4.73% CAGR
- Pan masala market: **~USD 5.28B (2023) → USD 8.28B (2032)**, ~4.4% CAGR
- India produces ~**68%** of the world's areca nut (~1.67 billion kg in 2022)
- 2023 trade: ~13.37M kg exported vs ~39.03M kg imported, so domestic demand is huge

> Market figures differ across research firms; cite the specific report when reusing them.

## 📚 References

[OpenCV Image Processing](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html) · [Preprocessing Guide](https://medium.com/@maahip1304/the-complete-guide-to-image-preprocessing-techniques-in-python-dca30804550c) · [Basic Image Ops](https://docs.opencv.org/4.x/d3/df2/tutorial_py_basic_ops.html) · [CLAHE](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html) · [Sharpening](https://medium.com/@sajjadhadi/mastering-opencv2-in-15-days-day-3-image-filtering-and-enhancement-ae1095f09aa5) · [GII Market Report](https://www.giiresearch.com/report/moi1440108-areca-nuts-market-share-analysis-industry-trends.html) · [IndexBox India Report](https://www.indexbox.io/store/india-areca-nuts-market-report-analysis-and-forecast-to-2020/) · [Perplexity](https://www.perplexity.ai/search/take-source-from-internet-and-u8Yt5A1qTmKcag1nGY9K3g)

---

### 👨‍💻 Built by **Harshal Suryavanshi** ([@HarshAIverse](https://github.com/HarshAIverse))

[GitHub](https://github.com/HarshAIverse) · [harshalsuryavanshi1106@gmail.com](mailto:harshalsuryavanshi1106@gmail.com)

*ArecaSort AI: Machine Learning & Vision Suite for Agricultural Grading*

**🌴 Built for the farmers who've been sorting by hand for generations. 🌴**