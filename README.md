```{=html}
<h1 align="center">
```
🌴 ArecaSort AI
```{=html}
</h1>
```
```{=html}
<h3 align="center">
```
An AI-Powered Automated Areca Nut Quality Grading and Sorting System
```{=html}
</h3>
```
```{=html}
<p align="center">
```
`<em>`{=html}"Smarter Sorting, Better Quality, Zero Manual
Intervention."`</em>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<a href="https://github.com/HarshAIverse/ArecaSort-AI/stargazers">`{=html}`<img src="https://img.shields.io/github/stars/HarshAIverse/ArecaSort-AI?style=for-the-badge&logo=github" alt="GitHub stars">`{=html}`</a>`{=html}
`<a href="https://github.com/HarshAIverse/ArecaSort-AI/network">`{=html}`<img src="https://img.shields.io/github/forks/HarshAIverse/ArecaSort-AI?style=for-the-badge&logo=github" alt="GitHub forks">`{=html}`</a>`{=html}
`<a href="https://github.com/HarshAIverse/ArecaSort-AI/issues">`{=html}`<img src="https://img.shields.io/github/issues/HarshAIverse/ArecaSort-AI?style=for-the-badge&logo=github" alt="GitHub issues">`{=html}`</a>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="https://github.com/user-attachments/assets/45d34d8e-4ce4-4016-8bdb-deec2ba352ec" alt="ArecaSort AI project banner" width="85%">`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

## 📌 Table of Contents

-   [Overview](#-overview)
-   [Problem Statement](#-problem-statement)
-   [Proposed Solution](#-proposed-solution)
-   [Features](#-features)
-   [Technology Stack](#-technology-stack)
-   [Workflow](#-workflow)
-   [Installation and Setup](#-installation-and-setup)
-   [Demo](#-demo)
-   [Dataset](#-dataset)
-   [Image Preprocessing](#-image-preprocessing)
-   [Model Development](#-model-development)
-   [Challenges and Lessons Learned](#-challenges-and-lessons-learned)
-   [Limitations and Future Work](#-limitations-and-future-work)
-   [Market Opportunity](#-market-opportunity)
-   [References](#-references)
-   [Author](#-author)

------------------------------------------------------------------------

## 🌱 Overview

**ArecaSort AI** is a machine learning and computer vision project
designed to classify areca nuts (betel nuts/supari) into three quality
grades using images.

Farmers and traders often grade areca nuts manually, a process that can
require substantial time, labour, and experience. This project explores
how image processing and machine learning can support faster, more
consistent grading.

The current prototype focuses on **three-class image classification**.
The long-term goal is to integrate the software with cameras and a
mechanical sorting system for automated physical separation.

> **Project domain:** Artificial Intelligence · Machine Learning ·
> Computer Vision · Agricultural Automation

## 🚨 Problem Statement

Areca nut grading is commonly carried out manually. Depending on
regional practices, commercial categories may include 1st Chali, 2nd
Chali, 3rd Chali, 1st Gotu, 2nd Gotu, Kole, and others.

Manual sorting presents several challenges:

-   **Time-consuming:** Large harvests can take days or weeks to grade.
-   **Labour-intensive:** Finding enough workers during busy periods can
    be difficult.
-   **Costly:** Labour and associated operating expenses add to the cost
    of processing.
-   **Inconsistent:** Results can vary with experience, fatigue, and
    working conditions.
-   **Difficult to scale:** Bulk traders need efficient ways to process
    large quantities.

One quintal equals 100 kg; therefore, 200 quintals represent 20,000 kg
of produce. Automating parts of the grading workflow could help reduce
this bottleneck.

## 💡 Proposed Solution

ArecaSort AI analyses an image of an areca nut and predicts one of three
quality grades.

1.  Capture or upload an image.
2.  Apply the selected image-preprocessing pipeline.
3.  Convert the image into a representation suitable for the trained
    model.
4.  Predict the quality grade.
5.  Display the result in the Streamlit application.
6.  In a future hardware version, use the prediction to direct the nut
    into a corresponding collection bin.

**Scope note:** The current prototype focuses on software-based
classification. Fully automated physical sorting is a future development
goal.

## ✨ Features

-   Image-based classification of three areca nut grades.
-   Image processing with OpenCV.
-   Background-removal experiments using `rembg`.
-   Dataset exploration and class-balancing experiments.
-   Decision tree and voting-ensemble experiments.
-   Streamlit application for model inference.
-   Saved model integration.
-   Future potential for camera, conveyor, actuator, and collection-bin
    integration.

## 🛠️ Technology Stack

  Technology             Purpose
  ---------------------- ----------------------------------------
  Python                 Core programming language
  OpenCV                 Image preprocessing
  NumPy and Pandas       Numerical operations and data handling
  Scikit-learn           Machine learning and model evaluation
  imbalanced-learn       SMOTE experiments
  rembg                  Image background removal
  Matplotlib / Seaborn   Data visualization
  Jupyter Notebook       EDA and model experiments
  Streamlit              Interactive application
  Pickle                 Model serialization
  Git and GitHub         Version control

## 🔄 Workflow

``` mermaid
flowchart TD
    A[Collect Areca Nut Images] --> B[Label and Prepare Dataset]
    B --> C[Preprocess Images]
    C --> D[Create Numerical Features]
    D --> E[Split Data for Training and Testing]
    E --> F[Train and Evaluate Model]
    F --> G[Save Selected Model]
    G --> H[Streamlit Application]
    H --> I[Upload or Capture Image]
    I --> J[Apply Matching Preprocessing]
    J --> K[Predict Quality Grade]
    K --> L[Display Prediction]
    L --> M[Future: Mechanical Sorting]
```

## ⚙️ Installation and Setup

### Prerequisites

-   Git
-   Python 3.12 (used in the example setup below)
-   pip

### 1. Clone the repository

``` bash
git clone https://github.com/HarshAIverse/ArecaSort-AI.git
cd ArecaSort-AI
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

``` powershell
py -3.12 -m venv areca
.\areca\Scripts\Activate.ps1
```

**Windows Command Prompt**

``` bat
areca\Scripts\activate.bat
```

**Linux / macOS**

``` bash
python3.12 -m venv areca
source areca/bin/activate
```

### 3. Install dependencies

If `setup.sh` is compatible with your operating system and creates the
intended environment, run:

``` bash
chmod +x setup.sh
./setup.sh
```

Alternatively, install dependencies directly:

``` bash
pip install -r required.txt
```

Use the setup script or the requirements file as appropriate for your
environment. Verify that the dependencies are installed into the same
environment used to run the app.

### 4. Configure API keys (if required)

If the app's news and weather features require these services, create a
`.env` file in the project root and add your keys:

``` env
NEWS_API_KEY=your_newsapi_key
WEATHER_API_KEY=your_weatherstack_key
```

Get keys from [NewsAPI](https://newsapi.org/) and
[Weatherstack](https://weatherstack.com/).

Keep `.env` out of version control. Add it to `.gitignore` and never
publish real API keys. These services are separate from the core
image-classification model.

### 5. Run the application

``` bash
streamlit run app/app.py
```

Open the local URL printed by Streamlit in your browser.

## 🎥 Demo

### Working prototype

```{=html}
<p align="center">
```
`<img src="https://github.com/user-attachments/assets/d2e7abeb-9f66-412c-a0fd-67628bf5b25f" alt="ArecaSort AI demo 1" width="80%">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="https://github.com/user-attachments/assets/23880484-78c3-45e9-84fa-61c84e819cfa" alt="ArecaSort AI demo 2" width="80%">`{=html}
```{=html}
</p>
```
### Problem context

```{=html}
<p align="center">
```
`<img src="https://github.com/user-attachments/assets/a84089b3-549b-4395-9d45-3acb3f683039" alt="Manual areca nut sorting" width="80%">`{=html}
```{=html}
</p>
```
## 📸 Dataset

The initial dataset was collected using a Nothing Phone (2a), as a
suitable public dataset for the required grades was difficult to find
when the project began.

**Dataset:** [Arecanut Image Dataset on
Kaggle](https://www.kaggle.com/datasets/subrahmanya090/arecanut)

### Sample images

```{=html}
<p align="center">
```
`<img src="https://github.com/user-attachments/assets/18195188-d94c-46e6-ab94-24997d598109" alt="Areca nut sample 1" width="25%">`{=html}
`<img src="https://github.com/user-attachments/assets/42472d13-a1e1-4f04-9129-676884ef478d" alt="Areca nut sample 2" width="25%">`{=html}
`<img src="https://github.com/user-attachments/assets/1ad17f1c-7765-47f2-b0da-89f35342de44" alt="Areca nut sample 3" width="25%">`{=html}
```{=html}
</p>
```
### Initial class distribution

  Grade            Images
  ----------- -----------
  Grade 1             559
  Grade 2             495
  Grade 3             528
  **Total**     **1,582**

### Dataset preparation

1.  Convert preprocessed images into numerical representations.
2.  Remove metadata columns such as `image_name` and `file_name`.
3.  Add a `grade` label to each dataset.
4.  Combine and shuffle the labelled datasets.
5.  Experiment with class balancing.
6.  Split data for training and evaluation.

Relevant files:

-   [Image-to-DataFrame
    script](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/img-to-df/df.py)
-   [EDA and model
    experiments](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/EDA/eda.ipynb)
-   [EDA folder and dataset
    files](https://github.com/HarshAIverse/ArecaSort-AI/tree/main/EDA)
-   [SMOTE
    dataset](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/EDA/arecanut-SMOTE.csv)
-   [Grade 3 oversampled
    dataset](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/EDA/arecanut-SMOTE-oversampled-grade3.csv)
-   [Grades 1 and 3 oversampled
    dataset](https://github.com/HarshAIverse/ArecaSort-AI/blob/main/EDA/arecanut-SMOTE-oversampled-grade1%263%3D1000.csv)

**Evaluation note:** Split the original dataset before applying
oversampling, and apply SMOTE only to the training data. This helps
prevent data leakage and overly optimistic test results.

## 🖼️ Image Preprocessing

The initial experiments used the following operations:

1.  Background removal with
    [`rembg`](https://github.com/danielgatis/rembg).
2.  Resizing to 128 × 128 pixels.
3.  Grayscale conversion.
4.  Gaussian blur.
5.  CLAHE (local contrast enhancement).
6.  Image sharpening.
7.  Canny edge detection.
8.  Normalization.

### Preprocessing examples

```{=html}
<p align="center">
```
`<img src="https://github.com/user-attachments/assets/dffbe152-a0c4-4ff2-b5a7-2975b6ece0fc" alt="Background removal example 1" width="22%">`{=html}
`<img src="https://github.com/user-attachments/assets/debada5f-a0c4-4ae4-a1a8-aaaeab5a8d3e" alt="Background removal example 2" width="22%">`{=html}
`<img src="https://github.com/user-attachments/assets/ee8bed3d-bc90-4d9e-b6d7-905318084191" alt="Background removal example 3" width="22%">`{=html}
`<img src="https://github.com/user-attachments/assets/e6e07296-2b03-419d-b76e-53263da302d9" alt="Background removal example 4" width="22%">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="https://github.com/user-attachments/assets/32f82095-8882-4584-a36b-af3ee7ffaa0c" alt="Preprocessed sample 1" width="25%">`{=html}
`<img src="https://github.com/user-attachments/assets/d86ecc22-cf83-44eb-9ac5-8e005fd6d2b5" alt="Preprocessed sample 2" width="25%">`{=html}
`<img src="https://github.com/user-attachments/assets/da59b50d-b5e9-4bb4-86ea-67bc985e82ef" alt="Preprocessed sample 3" width="25%">`{=html}
```{=html}
</p>
```
### Key observation

More preprocessing does not always mean better results. In the initial
experiments, sharpening and Canny edge detection appeared to reduce
useful colour and surface information, making Grade 1 and Grade 3 harder
to distinguish.

A simpler pipeline---potentially ending after CLAHE---was identified as
a hypothesis to test. It should be compared with the original pipeline
using controlled experiments.

## 🤖 Model Development

### 1. Baseline decision tree

The initial model was a `DecisionTreeClassifier`.

``` python
DecisionTreeClassifier(
    random_state=42,
    min_samples_split=10,
    min_samples_leaf=1
)
```

**Reported accuracy:** approximately 64%.

### 2. Bagging experiments

A custom `create_bagged_data()` function was used to generate sampled
datasets and evaluate multiple decision trees. The experiments varied
the number of bags, sample size, tree depth, and dataset balancing.

Some individual bags achieved reported test accuracy as high as 88%, but
performance on new frontend images was inconsistent.

### 3. Hyperparameter tuning

The experiments tested the `gini` and `entropy` splitting criteria,
different values of `min_samples_split`, and limits on `max_depth`.

Example configuration:

``` python
DecisionTreeClassifier(
    criterion="entropy",
    random_state=42,
    min_samples_split=5,
    min_samples_leaf=1,
    max_depth=40
)
```

### 4. Voting classifier

Hard voting was also tested across multiple decision tree estimators:

``` python
VotingClassifier(
    estimators=clfs,
    voting="hard",
    weights=weights,
    n_jobs=-1
)
```

Different weights and dataset versions were evaluated. The ensemble did
not consistently resolve confusion between Grade 1 and Grade 3.

### 5. Best reported experimental result

The highest individual test accuracy reported during the experiments was
approximately **89%** using a decision tree trained on a sampled,
balanced dataset. The corresponding saved model was named
`bagging+dtree+voting+data3(bag5)` in the project experiments.

However, frontend testing showed that Grade 3 was frequently predicted
as Grade 1. The 89% result should therefore be considered an
experimental test score---not validated real-world performance---until
it is reproduced on a clean, independent test set.

### Experiment summary

  ------------------------------------------------------------------------
  Experiment                         Reported result Observation
  --------------------- ---------------------------- ---------------------
  Baseline decision                              64% Limited initial
  tree                                               performance

  Bagged decision trees                    Up to 88% Results varied by
                                                     sampled dataset

  Tuned decision trees    Up to 87% in reported runs Hyperparameters
                                                     affected performance

  Voting ensembles          Approximately 83--87% in Ensembling did not
                                       reported runs resolve the main
                                                     confusion

  Selected individual              Approximately 89% Grade 3 remained
  tree                                               difficult in frontend
                                                     testing
  ------------------------------------------------------------------------

Scores should only be compared directly when they use the same
independent test set and evaluation protocol.

## 🔍 Challenges and Lessons Learned

### Grade 1 versus Grade 3

These grades can have similar brown and dark-brown appearances, while
Grade 3 may also contain black or grey surface variations. The model
frequently confused these classes.

### Preprocessing may remove useful information

Grayscale conversion discards colour information, and edge detection
emphasizes boundaries instead of the full surface appearance. These
transformations may be unhelpful when colour and texture are important
grading cues.

### A small dataset limits generalization

The initial dataset contained 1,582 images. Additional samples are
needed to represent different lighting conditions, camera angles,
backgrounds, nut varieties, and surface characteristics.

### Test accuracy is not the whole story

A model can perform well on one split but fail on images submitted
through an application. Possible causes include preprocessing
differences, feature-order mismatches, overfitting, data leakage, and
differences between test images and real inputs. These should be
investigated systematically.

> **Key lesson:** Reliable agricultural AI requires consistent
> preprocessing, representative data, leakage-free evaluation, and
> per-class metrics---not just a high accuracy score.

## 📈 Market Opportunity

Potential users of automated areca nut grading include:

-   Farmers and agricultural cooperatives.
-   Wholesale traders.
-   Areca nut processing centres.
-   Agricultural equipment manufacturers.
-   Large-scale suppliers.

Potential value includes more consistent grading, reduced reliance on
manual sorting, higher processing capacity, and future integration with
agricultural machinery.

Market estimates vary by source, year, and market definition. Verify
figures before using them in a business plan or investor presentation.

## ⚠️ Current Limitations

-   The prototype classifies three grades rather than all commercial
    categories.
-   The initial dataset is relatively small and smartphone-collected.
-   Reliable performance on unseen field images has not yet been
    established.
-   Grade 3 recognition remains a key challenge.
-   Physical sorting hardware has not been validated as part of the
    current prototype.
-   Processing throughput and cost savings have not yet been measured in
    field trials.

## 🚀 Future Improvements

1.  **Improve preprocessing:** Compare RGB, grayscale, HSV, and Lab
    inputs; test CLAHE without additional sharpening or edge detection.
2.  **Expand the dataset:** Collect more examples of each grade under
    varied conditions and verify labels with experienced graders.
3.  **Explore deep learning:** Evaluate CNNs and transfer-learning
    architectures such as MobileNet, EfficientNet, and ResNet.
4.  **Strengthen evaluation:** Use stratified splits, training-only
    oversampling, confusion matrices, per-class precision/recall/F1, and
    an independent test set.
5.  **Build sorting hardware:** Integrate a camera, controlled lighting,
    conveyor or feeding mechanism, controller, actuators, and separate
    collection bins.
6.  **Conduct field trials:** Measure grading reliability, throughput,
    maintenance needs, and cost per kilogram processed.

## 📚 References

1.  [OpenCV --- Image Processing
    Tutorials](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html)
2.  [OpenCV --- Basic Image
    Operations](https://docs.opencv.org/4.x/d3/df2/tutorial_py_basic_ops.html)
3.  [OpenCV --- CLAHE and Histogram
    Equalization](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html)
4.  [OpenCV --- Canny Edge
    Detection](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)
5.  [rembg --- Background Removal](https://github.com/danielgatis/rembg)
6.  [Image Sharpening
    Techniques](https://medium.com/@sajjadhadi/mastering-opencv2-in-15-days-day-3-image-filtering-and-enhancement-ae1095f09aa5)
7.  [Arecanut Dataset ---
    Kaggle](https://www.kaggle.com/datasets/subrahmanya090/arecanut)
8.  [Areca Nuts Market
    Research](https://www.giiresearch.com/report/moi1440108-areca-nuts-market-share-analysis-industry-trends.html)
9.  [India Areca Nuts Market
    Report](https://www.indexbox.io/store/india-areca-nuts-market-report-analysis-and-forecast-to-2020/)
10. [Areca Nut Prices ---
    AgriPlus](https://agriplus.in/price/arecanut-betelnut-supari/karnataka/karwar-uttar-kannad/yellapur)

## 👨‍💻 Author

**Harshal Suryavanshi**\
GitHub: [@HarshAIverse](https://github.com/HarshAIverse)\
Email: <harshalsuryavanshi1106@gmail.com>

**ArecaSort AI --- Machine Learning and Computer Vision for Agricultural
Quality Grading**

------------------------------------------------------------------------

```{=html}
<p align="center">
```
🌴 `<strong>`{=html}ArecaSort AI`</strong>`{=html}`<br>`{=html}
`<em>`{=html}Building smarter agricultural solutions through AI and
automation.`</em>`{=html}`<br>`{=html}`<br>`{=html} ⭐ If you find this
project interesting, consider starring the repository!
```{=html}
</p>
```
