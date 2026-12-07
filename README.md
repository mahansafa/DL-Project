# Dashcam collision prediction & Amazon review analysis

**Quera AI Bootcamp · Project 2**

How much can a model infer from a few seconds of driving or a few lines of text? This team project studies two problems with different kinds of evidence. The vision experiments compare detecting an incident in a complete recording with anticipating it from earlier frames. The language experiments predict the star rating a reviewer gave and whether other readers found the review helpful.

[Vision notebooks](image_neural_network/) · [Review notebooks](sentiment_analysis/) · [Dashboard archive · ZIP](project2_dashboard_v5.zip) · [Contributing](CONTRIBUTING.md)

## Results at a glance

| Task | Model | Evaluation data | Recorded result |
| --- | --- | --- | --- |
| [Incident detection](image_neural_network/accident_mil_model_final.ipynb) | Two temporal models and a linear classifier | 300 held-out Nexar training videos | **0.811 F1** · 0.877 ROC-AUC |
| [Collision anticipation](image_neural_network/anticipation_model%20%283%29.ipynb) | LightGBM + 1D CNN | 1,344 official Nexar test clips | **0.753 public mAP** · **0.748 private mAP** |
| [Star rating](sentiment_analysis/part3_final%20%282%29.ipynb) | DeBERTa-v3-base | 10,000 held-out reviews, 2,000 per rating | **69.49% accuracy** · 0.6945 macro F1 |
| [Review helpfulness](sentiment_analysis/helpfulness_prediction_v3.ipynb) | Stacked text models | 20,000 test reviews | **0.7331 ROC-AUC** |

These numbers come from saved notebook outputs. Each row links to its evaluation. The two vision tasks use different clips and prediction targets, so their scores answer different questions.

## Explore the dashboard

The Streamlit dashboard bundles the charts, data and fonts for both tracks. To explore the results without training any models, download the [dashboard ZIP](project2_dashboard_v5.zip) and run these commands in the download directory with a Python environment active.

```bash
python -m zipfile -e project2_dashboard_v5.zip .
cd project2_dashboard
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run from inside `project2_dashboard/` so Streamlit loads the theme and bundled fonts. The dashboard has its own requirements file and needs Streamlit 1.66 or newer.

## Getting started

To inspect a result, open the corresponding notebook above. To reproduce it, open the notebooks below in Google Colab and follow the order for that task. Most notebooks include Persian explanations alongside Python code.

- **Runtime** — Use a GPU for video feature extraction and transformer fine-tuning. The recorded runs used a T4. The final rating comparison runs on CPU.
- **Storage** — Mount Google Drive when prompted. Keep the same output folder across stages so later notebooks can find the cached features and predictions.
- **Data** — The repository contains notebooks and sample submissions. Supply the review CSVs separately. The vision notebooks download [Nexar Collision Prediction](https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction) using a Hugging Face token. Set `HF_TOKEN` in Colab Secrets or enter it at the notebook prompt.

### Local notebook viewer

```bash
git clone https://github.com/mahansafa/DL-Project.git
cd DL-Project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The [requirements file](requirements.txt) covers the base Jupyter environment. Local training also requires adapting Colab-specific cells and Drive paths, plus task dependencies such as PyTorch, Transformers, OpenCV, LightGBM and Plotly.

## Vision · Nexar dashcam video

### Did an incident occur?

1. [Extract features](image_neural_network/accident_preprocessing_%283%29%281%29.ipynb) from the full recording at 5 frames per second. Each sampled frame contributes CLIP and DINOv2 embeddings plus motion measurements. The presence of `time_of_event` defines the label. Its value never determines which frames the model sees.
2. [Train and evaluate the temporal models](image_neural_network/accident_mil_model_final.ipynb) using five-fold cross-validation on 1,200 development videos. The notebook compares attention pooling, max pooling and a linear baseline before evaluating on the remaining 300 videos.

The linear baseline scored 0.745 F1. A tuned max-pooling model using motion and feature changes reached 0.807. Combining it with a second temporal model and the baseline raised F1 to **0.811**.

**Drive folder** — `MyDrive/accident_detection/` contains the feature cache and split assignments. Look in `mil_runs/test_results.csv` for metrics and `mil_runs/test_predictions.csv` for individual predictions.

### Can the model anticipate an incident?

1. [Prepare the anticipation dataset](image_neural_network/anticipation_preprocess%20%283%29.ipynb) at 10 frames per second with DINOv2-small. This pipeline writes its own feature cache under `MyDrive/project2/anticipation/`.
2. [Train and score the risk model](image_neural_network/anticipation_model%20%283%29.ipynb) using two seconds of recent frames. LightGBM scores the last frame and a 1D CNN uses the sequence. The notebook groups duplicate training videos in the same fold.

The official positive clips end **0.5, 1.0 or 1.5 seconds before the event**. The notebook computes mean average precision across these horizons using the Nexar evaluation script. Predictions and scores are in `results/submission.csv` and `results/test_results.csv`.

Other video experiments include [ResNet-18 + LSTM](image_neural_network/resnet18_lstm_v2.ipynb), [YOLOv8 + LSTM](image_neural_network/neural_model.ipynb) and [MViT with test-time augmentation](image_neural_network/mvit_training_tta.ipynb).

## Language · Amazon reviews

### Predict a rating from 1 to 5 stars

Place `train_data.csv` and `test_data.csv` in `MyDrive/project2/`. The optional [exploratory analysis](sentiment_analysis/task_1.ipynb) also reads `title_brand.csv`.

| Order | Notebook | What it produces |
| --- | --- | --- |
| 1 | [Prepare reviews and train TF-IDF baselines](sentiment_analysis/part3_sentiment%282%29.ipynb) | Cleaned train and test tables, fixed splits and baseline probabilities |
| 2 | [Fine-tune transformers](sentiment_analysis/part3_finetune%20%284%29.ipynb) | Checkpoints, training history and probabilities for MiniLM, DistilRoBERTa, RoBERTa and DeBERTa |
| 3 | [Compare models and export predictions](sentiment_analysis/part3_final%20%282%29.ipynb) | Holdout metrics, error analysis and [q2_submission.csv](sentiment_analysis/q2_submission.csv) |

**Why DeBERTa?** The ensemble led on validation by 0.22 percentage points, but the confidence interval for that difference included zero. The team selected the single model before evaluating on the holdout. It predicted the exact rating for 69.49% of reviews and landed within one star for 97.85%.

### What else can review text reveal?

- [Helpfulness](sentiment_analysis/helpfulness_prediction_v3.ipynb) defines a positive review as one with at least two helpful votes. The stacked model scored 0.7360 ROC-AUC on products seen during training and 0.6970 on unseen products. This notebook reads from a relative `data/` directory.
- [Incentivized reviews](sentiment_analysis/bonus_incentivized_reviews%20%281%29.ipynb) explores how possible incentives affect product rankings. The scores flag reviews for further inspection. They do not establish that an individual reviewer received an incentive. See also the [MiniLM follow-up](sentiment_analysis/bonus_minilm_finetune_%282%29.ipynb).
- [Hidden Markov models](sentiment_analysis/task_3-HMM.ipynb) provide separate two-class and three-class experiments with their own prediction files.
