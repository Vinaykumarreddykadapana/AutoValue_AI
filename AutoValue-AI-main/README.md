# AutoValue AI

AutoValue AI is an end-to-end machine learning project for estimating used vehicle selling prices and classifying vehicles into price categories. I built it in Databricks Free Edition to explore how supervised learning models can be developed, compared, registered and deployed within a single data platform.

The project covers data ingestion, feature engineering, model selection, explainability, batch inference, monitoring, a SQL dashboard and a Streamlit application. Both prediction tasks use the same vehicle dataset.

## Architecture

```mermaid
flowchart TD
    A[Used vehicle CSV] --> B[Bronze: raw data]
    B --> C[Silver: cleaned data]
    C --> D[Gold: ML features]
    D --> E[Preprocessing and train-test split]
    E --> F[Regression models]
    E --> G[Classification models]
    F --> H[Evaluation and tuning]
    G --> H
    H --> I[MLflow and Unity Catalog Model Registry]
    I --> J[Batch predictions]
    D --> J
    J --> K[Model monitoring]
    J --> L[Databricks SQL dashboard]
    K --> L
    I --> M[Unity Catalog volume: exported models]
    M --> N[Streamlit on Databricks Apps]
```

## Technology stack

| Component | Technology |
| --- | --- |
| Development environment | Databricks Free Edition, Python, SQL |
| Data processing | PySpark, pandas, NumPy |
| Storage | Delta Lake, Unity Catalog |
| Machine learning | scikit-learn, XGBoost, neural networks |
| Experiment tracking and registry | MLflow |
| Visualisation | Databricks SQL dashboards |
| Workflow orchestration | Databricks Jobs |
| Application | Streamlit, Databricks SDK, Databricks Apps |
| Model export | joblib, Unity Catalog volumes |

## Dataset and prediction targets

The input is a used vehicle dataset containing vehicle specifications, ownership information, usage and selling prices. The regression target is `selling_price`; the classification target is `price_category`, derived from selling price. The original dataset download URL and category thresholds are not documented here; refer to the ingestion and feature engineering notebooks for the exact definitions.

The models use the following 13 input features:

| Feature | Description |
| --- | --- |
| `km_driven` | Total distance driven |
| `fuel` | Fuel type |
| `seller_type` | Seller category |
| `transmission` | Transmission type |
| `owner` | Ownership history |
| `mileage` | Recorded mileage |
| `engine` | Engine capacity |
| `max_power` | Maximum power |
| `seats` | Seating capacity |
| `brand` | Vehicle manufacturer |
| `vehicle_age` | Vehicle age |
| `km_per_year` | Distance driven divided by age, with a minimum age of one |
| `power_to_engine_ratio` | Maximum power divided by engine capacity |

### Engineered features

Notebook `04_gold_feature_engineering` derives three features from the cleaned data.

**Vehicle age**, using a fixed reference year of 2026:

$$
\text{Vehicle Age} = \text{Reference Year} - \text{Manufacturing Year}
$$

**Kilometres driven per year**, with the age floored at one year so that new vehicles do not cause division by zero:

$$
\text{KM per Year} = \frac{\text{Total Kilometres Driven}}{\max(\text{Vehicle Age},\ 1)}
$$

**Power-to-engine ratio**, calculated only when engine capacity is greater than 0 (otherwise the value is left empty):

$$
\text{Power-to-Engine Ratio} = \frac{\text{Maximum Power (bhp)}}{\text{Engine Capacity (cc)}}
$$

The Streamlit app calculates `km_per_year` and `power_to_engine_ratio` the same way from the user's inputs.

The project uses an 80/20 train-test split with random state 42. The recorded batch prediction table contains 1,386 test predictions. Selling price and its derived category must not be included as input features for either model.

## Data engineering

The project follows a medallion architecture under the `autovalue` catalog.

- **Bronze:** ingest the source CSV and preserve raw records.
- **Silver:** clean and standardise vehicle attributes, convert numeric fields and handle invalid or missing values.
- **Gold:** create model-ready features, prediction outputs, monitoring records and dashboard views.

The feature table is `autovalue.gold.ml_features`. Preprocessing is incorporated into the trained scikit-learn pipelines so that inference uses the same transformations as training. Exploratory analysis examines distributions, relationships between vehicle attributes and price, and potential data quality issues.

## Machine learning

### Regression

The regression task estimates a continuous vehicle selling price. The notebook series covers linear regression, polynomial regression, regularised regression (Ridge, Lasso and Elastic Net), K-nearest neighbours, support vector regression, decision trees, random forests, boosting and neural network regression.

Models are compared using MAE, RMSE and R². MAE is particularly useful for interpreting the typical absolute prediction error in the target currency.

### Classification

The classification task predicts a vehicle's price category. The notebook series covers logistic regression, K-nearest neighbours, Naive Bayes, support vector machines, decision trees, random forests, boosting and neural network classification. Ensemble learning is also explored.

Evaluation includes accuracy and weighted precision, recall and F1-score. Classification results should also be examined by category, particularly when the classes are imbalanced.

### Tuning and explainability

The hyperparameter tuning notebook selects candidate estimators for each task. The evaluation and explainability notebooks provide a separate stage for examining model performance and understanding the influence of input features. The fitted pipelines are registered rather than exporting only the final estimator.

Exact winning algorithms, hyperparameters and evaluation scores should be taken from the notebook outputs and MLflow runs. No unverified performance scores are reported here.

## MLflow and model registry

The project uses the Unity Catalog registry (`databricks-uc`) and the MLflow experiment `/Shared/AutoValue_AI`.

| Registered model | Inference URI |
| --- | --- |
| Price regression | `models:/autovalue.ml.price_regression@champion` |
| Price classification | `models:/autovalue.ml.price_classification@champion` |

Model signatures and input examples are logged during registration. The `champion` alias identifies the version selected for inference, allowing consumers to load the selected model without hardcoding a version number.

## Batch predictions and monitoring

Notebook `29_batch_predictions` loads the registered models and writes predictions to `autovalue.gold.test_predictions`. The output contains actual and predicted prices, actual and predicted categories, absolute errors and the input features.

Notebook `30_model_monitoring` appends evaluation records to `autovalue.gold.model_monitoring`, including MAE, RMSE, R², accuracy, weighted precision, recall, F1 and a price distribution PSI statistic.

The current PSI compares actual and predicted price distributions. It is a distribution comparison, not a validated measure of temporal feature drift. Monitoring is based on labelled test data rather than a live production feedback stream. Repeated runs on unchanged test data do not demonstrate changing model performance.

## SQL dashboard

The dashboard is named **AutoValue AI - Vehicle Price Intelligence**. It uses four SQL views:

| View (under `autovalue.gold`) | Purpose |
| --- | --- |
| `dashboard_kpis` | Prediction count, average prices, MAE, RMSE and classification accuracy |
| `dashboard_categories` | Category counts, average prices and errors |
| `dashboard_predictions` | Actual versus predicted values, residuals and classification results |
| `dashboard_monitoring` | Historical monitoring records and status indicators |

The dashboard provides an overview of prediction quality and a way to investigate errors across vehicle price categories.

## Workflow orchestration

The Databricks Job `AutoValue_AI_Pipeline` is configured with the following sequential dependencies:

```mermaid
flowchart LR
    A[bronze_ingestion] --> B[silver_cleaning]
    B --> C[gold_feature_engineering]
    C --> D[batch_predictions]
    D --> E[model_monitoring]
```

The job uses serverless notebook tasks. A full run completed with all five tasks succeeding (bronze ingestion 21s, silver cleaning 13s, gold feature engineering 9s, batch predictions 37s, model monitoring 14s). A recurring schedule has not been confirmed.

![AutoValue_AI_Pipeline job run in Databricks, with all five tasks succeeded](screenshots/databricks_job_pipeline_run.png)

The batch notebook should load its inputs and registered models independently of interactive notebook state. Dashboard views read the underlying tables; dashboard refresh behaviour is managed separately.

## Streamlit application

The application runs directly on Databricks Apps. Users enter vehicle specifications, and the application calculates the two derived features, arranges the inputs in the expected model feature order and returns a price estimate and price category. It also displays derived features and provides a downloadable JSON prediction response.

[Open AutoValue AI](https://autovalue-ai-7474650585809222.aws.databricksapps.com/)

**Vehicle input form**, with both models loaded:

![AutoValue AI Streamlit app: vehicle information form](screenshots/streamlit_vehicle_input.png)

**Prediction results** for a 12-year-old second-owner BMW diesel (automatic, 70,000 km, 2000 cc, 220 bhp, 5 seats): an estimated selling price of ₹2,090,062.00, price category 2, 5,833.33 km per year and a power-to-engine ratio of 0.1100.

![AutoValue AI Streamlit app: prediction results and vehicle insights](screenshots/streamlit_prediction_results.png)

The application has been deployed and tested. The link requires appropriate Databricks access and is not a public anonymous endpoint. Availability depends on the workspace and app state.

### Model artifacts

Notebook `33_model_export` exports the fitted pipelines and supporting configuration to `/Volumes/autovalue/ml/model_exports/`:

```text
price_regression.joblib
price_classification.joblib
model_metadata.json
app_config.json
```

The application reads the models and configuration through the Databricks SDK using its service principal. Only `USE CATALOG`, `USE SCHEMA` and `READ VOLUME` are required for this model-file access. No credentials are hardcoded in the application.

## Repository structure

The notebooks are exported from the Databricks workspace folder `/AutoValue_AI` in Jupyter format, with their outputs.

```text
AutoValue-AI/
├── README.md
├── notebooks/
│   ├── 00_project_setup … 05_data_preprocessing      Setup, ingestion, cleaning, EDA and preprocessing
│   ├── 06_linear_regression … 14_neural_network_regression          Regression experiments
│   ├── 15_logistic_regression … 22_neural_network_classification    Classification experiments
│   ├── 23_ensemble_learning, 24_model_comparison
│   ├── 25_hyperparameter_tuning
│   ├── 26_model_evaluation, 27_model_explainability
│   ├── 28_mlflow_model_registry
│   ├── 29_batch_predictions
│   ├── 30_model_monitoring
│   ├── 31_databricks_sql_dashboard
│   └── 33_model_export
├── autovalue_app/
│   ├── app.py
│   ├── app.yaml
│   └── requirements.txt
└── screenshots/
    ├── databricks_job_pipeline_run.png
    ├── streamlit_vehicle_input.png
    └── streamlit_prediction_results.png
```

The workflow job (step 32) is configured in the Databricks Jobs UI, so it has no notebook.

## Setup and reproduction

1. Create or open a Databricks Free Edition workspace with serverless compute and Unity Catalog access.
2. Import the project notebooks and upload the original vehicle CSV to the input location used by the ingestion notebook.
3. Run the setup, ingestion, cleaning, feature engineering and preprocessing notebooks in order. Check the catalog and table names before running downstream notebooks.
4. Run the regression and classification experiments, comparison, tuning and evaluation notebooks.
5. Register the selected models in Unity Catalog and assign the `champion` alias to the intended versions.
6. Run batch predictions and monitoring, then create the SQL dashboard views and dashboard datasets.
7. Configure the Databricks Job with the five tasks shown above and verify a complete run.
8. Run `33_model_export` to create the model files and application configuration. Create a Databricks App and deploy the `autovalue_app` workspace folder.
9. Grant the app service principal the required catalog, schema and volume permissions, then open the app and test a prediction.

Example permissions (replace the placeholder with your own app's application ID):

```sql
GRANT USE CATALOG ON CATALOG autovalue TO `<app-application-id>`;
GRANT USE SCHEMA ON SCHEMA autovalue.ml TO `<app-application-id>`;
GRANT READ VOLUME ON VOLUME autovalue.ml.model_exports TO `<app-application-id>`;
```

The deployed application's requirements were adjusted to resolve Databricks-managed dependency conflicts:

```text
streamlit
databricks-sdk
scikit-learn==1.7.2
pandas
numpy
joblib
xgboost
scipy
cloudpickle
```

Use the exported model metadata to check training and inference package compatibility. Only load trusted joblib artifacts. Do not commit credentials, tokens, private data or restricted datasets to GitHub.

## Limitations

- The model learns from historical vehicle records and does not incorporate live market prices, location-specific demand or vehicle inspection reports.
- Price categories depend on the target construction in the feature engineering notebook. Category thresholds and preprocessing should be fitted or defined without test-set leakage.
- The current monitoring process is a test-data evaluation rather than production drift detection.
- The Streamlit app uses exported model files; changing the registry alias alone does not update those files. Re-export and refresh the application resources when promoting a new model.
- Dependency versions other than scikit-learn are not fully pinned in the deployed app, which limits reproducibility.
- The project is a portfolio implementation, not a production vehicle valuation service. Predictions should be treated as estimates.

## Learning outcomes

Building this project helped me understand the differences between regression and classification algorithms on the same dataset, how feature engineering and preprocessing affect model behaviour, and how to move from notebook experiments to a deployed application. It also provided practical experience with Delta Lake, MLflow, model versioning, workflow dependencies and service-principal permissions in Unity Catalog.

## Future improvements

- Add new vehicle data and evaluate models on a time-based holdout.
- Implement feature drift monitoring against a training baseline and track performance when new labels become available.
- Add automated data quality checks and model promotion criteria.
- Include prediction intervals and category-level error analysis.
- Introduce dependency locking, automated tests and a controlled model refresh workflow.
- Explore a dedicated REST inference API if required by external consumers.

## Project status

Data processing, model development, registration, batch inference, monitoring, dashboard creation, a full workflow job run and Streamlit deployment are complete. The notebooks, app source and screenshots are published in this repository. A recurring job schedule remains to be configured.
