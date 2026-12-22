# Water quality prediction in the Río de la Plata (`ica-water-quality-ml`)

Machine learning and satellite remote sensing project analyzing how environmental, microbiological, physicochemical, and demographic conditions affect surface water quality along the Río de la Plata coastline.

Developed as Mentoring Project 7 (*El impacto de las condiciones ambientales en la calidad del agua del Río de la Plata*) by **Group 2** for the *Diplomatura en Ciencia de Datos, Aprendizaje Automático y sus Aplicaciones* (DiploDatos 2025, FAMAF – Universidad Nacional de Córdoba).

**Authors:** Macarena Benitez, Eduardo Castro Luna, Federico Gutierrez, Mauro Wolowski.

---

## Project goal and scope

Coastal water quality in the Metropolitan Area of Buenos Aires (AMBA) and Greater La Plata reflects industrial discharges, sewage infrastructure gaps, urban runoff, and seasonal algal blooms. Field monitoring campaigns collect physical, chemical, and microbiological parameters to compute a continuous Water Quality Index (`ica`, *Índice de Calidad del Agua*), but field records frequently suffer from missing measurements, sensor limits of quantification (`<LOQ`), and inconsistent manual entry.

This project addresses two objectives:

1. **Supervised `ica` prediction (main track):** Curate historical coastal monitoring and municipal census records, engineer leakage-free tabular datasets, and train and compare supervised regression models to predict the continuous `ica` score from physicochemical, microbiological, visual, seasonal, and demographic predictors.
2. **Satellite remote sensing integration (complementary track):** Evaluate whether the Normalized Difference Chlorophyll Index (`NDCI`) derived from Sentinel-2 Surface Reflectance imagery via Google Earth Engine can calibrate and replace incomplete in-situ chlorophyll-a (`clorofila_a_ug_l`) measurements to construct an adapted satellite-assisted water quality index.

```mermaid
flowchart LR
    RAW["Raw dataset (613 rows, 45 cols)"] --> TP1["TP1: Exploratory data analysis"]
    S2["Sentinel-2 L2A (Google Earth Engine)"] --> TP1
    TP1 --> TP2["TP2: Data curation and filtering (509 rows, 24 cols)"]
    TP2 --> SETA["Dataset A: Full features (25 encoded predictors)"]
    TP2 --> SETB["Dataset B: Collinearity pruned |r| <= 0.85 (24 predictors)"]
    SETA --> SPLIT["80/20 Train-Test split + KNN(k=7) + Scaling (std / norm)"]
    SETB --> SPLIT
    SPLIT --> TP3["TP3: Hyperparameter search and model comparison"]
    TP3 --> BEST["Selected model: XGBoost on A_std (R2 = 0.709, RMSE = 6.314)"]
    S2 --> COMP["TP3 Complementary: NDCI calibration and adapted ICA-NSF"]
    RAW --> COMP
```

---

## Data sources

The primary dataset (`Conexiones_Transparentes.csv`, **613 rows × 45 columns**) integrates seasonal coastal sampling campaigns conducted between **2021 and 2024** (`verano`, `otoño`, `invierno`, `primavera`) across monitoring stations in CABA, Tigre, San Fernando, San Isidro, Vicente López, Avellaneda, Quilmes, Berazategui, Ensenada, and Berisso.

| Source | Variable group | Original columns |
| :--- | :--- | :--- |
| **Environmental monitoring agencies** | Target and quality class | `ica` (continuous target), `calidad_de_agua` (ordinal class) |
| **Environmental monitoring agencies** | Station and temporal metadata | `orden`, `codigo`, `sitios`, `fecha`, `año`, `campaña` |
| **Environmental monitoring agencies** | Visual binary indicators | `olores`, `color`, `espumas`, `mat_susp` |
| **Environmental monitoring agencies** | Physicochemical parameters | `tem_agua`, `tem_aire`, `od`, `ph`, `nitrato_mg_l`, `nh4_mg_l`, `p_total_l_mg_l`, `fosf_ortofos_mg_l`, `dbo_mg_l`, `dqo_mg_l`, `turbiedad_ntu`, `hidr_deriv_petr_ug_l`, `cr_total_mg_l`, `cd_total_mg_l` |
| **Environmental monitoring agencies** | Microbiological and algal indicators | `colif_fecales_ufc_100ml`, `escher_coli_ufc_100ml`, `enteroc_ufc_100ml`, `clorofila_a_ug_l`, `microcistina_ug_l` |
| **2022 National Census & Programa de Estudios del Conurbano** | Geographic, demographic, and economic context | `gobierno_local`, `sitio`, `latitud`, `longitud`, `Poblacion_partido`, `Personas_con_cloacas`, `Actividad_principal`, and 7 municipal economic sector rankings (`0`–`7`): `Agricultura, ganadería, caza y silvicultura`, `Pesca...`, `Explotación de minas y canteras`, `Industria Manufacturera`, `Electricidad, gas y agua`, `Construcción`, `Servicios` |
| **Copernicus Sentinel-2 (`COPERNICUS/S2_SR_HARMONIZED`)** | Complementary satellite optical bands | Red (`B4`), Red Edge 1 (`B5`), and `NDCI = (B5 - B4) / (B5 + B4)` at 30 m aggregation |

---

## Project stages and methodology

### 1. Exploratory data analysis (`TP1`)

Notebook: `TP1/M07_TP1.ipynb`

The initial audit of the 613 records identified structural, formatting, and statistical constraints that shaped the curation pipeline:

- **Type corruption from text markers:** Most numerical columns loaded as `object` strings because unmeasured entries contained free-text annotations (`"no se midió"`, `"no se pudo calcular"`, `"inaccesible"`, `"en obra"`, `"no muestreó"`, `"s/i"`).
- **Target availability:** Out of 613 rows, `ica` contained 53 `NaN` values and 51 non-numeric text strings, leaving **509 usable target records**.
- **Date and numeric formatting errors:** `fecha` mixed `dd/mm/yyyy` strings, Excel serial integers (`45623` → `27/11/2024`, `45628` → `02/12/2024`), and typographical errors (`31/10/0202`). `Poblacion_partido` and `Personas_con_cloacas` used Spanish thousands-separator dots (e.g., three-digit dot groupings), causing floating-point misparsing.
- **Left-censored (`<LOQ`) measurements:** Chemical and biological columns (`dbo_mg_l`, `dqo_mg_l`, `cr_total_mg_l`, `cd_total_mg_l`, `clorofila_a_ug_l`, `microcistina_ug_l`, `fosf_ortofos_mg_l`, `nitrato_mg_l`, `nh4_mg_l`) contained values formatted as `<x` (below limit of quantification). Comparative histograms substituting `<x` with `0` versus `x` showed severe distribution distortion whenever valid numeric observations existed below `x` (for example, `clorofila_a_ug_l` contained 149 entries marked `<10.000` alongside 156 measured numeric values below `10 µg/L`).
- **Deterministic station-to-municipality association:** Census and municipal columns exhibited 52.69% missing values, whereas `codigo` had 0% missing values. A contingency analysis between `codigo` and `gobierno_local` yielded $\chi^2 = 2610.0$ ($p < 0.0001$, Cramér's $V = 1.0$), confirming that the two-letter prefix of `codigo` uniquely identifies each municipality.
- **Preliminary satellite inspection:** Seasonal Sentinel-2 composites (2021–2022, `<20%` cloud cover) showed higher coastal `NDCI` green intensity in spring than in winter, consistent with temperature- and light-driven phytoplankton growth.

---

### 2. Data curation and feature engineering (`TP2`)

Notebook: `TP2_version_3_con_correcciones_obligatorias/TP2_mentoria.ipynb`  
Reusable package: `TP2_version_3_con_correcciones_obligatorias/tp2_utils/`

Data cleaning and preprocessing follow an 11-step reproducible pipeline:

1. **Categorical normalization and deterministic census recovery:**
   - Converted Excel serial dates and valid `dd/mm/yyyy` strings to datetime; coerced invalid strings to `NaT`.
   - Normalized `campaña` to lowercase (`verano`, `otoño`, `invierno`, `primavera`), setting invalid annotations to null.
   - Mapped binary visual columns (`olores`, `color`, `espumas`, `mat_susp`) to `0` (*Ausente*) and `1` (*Presente*).
   - Cleaned `calidad_de_agua` and `año`, and imputed missing municipal Census 2022 attributes (`Poblacion_partido`, `Personas_con_cloacas`) directly from the two-character municipality prefix in `codigo`.
2. **Outlier removal and `<LOQ` treatment:**
   - Removed Spanish thousands-separator dots in `Poblacion_partido` and `Personas_con_cloacas`.
   - Replaced `<0.10` in `hidr_deriv_petr_ug_l` with `0 µg/L` because the lowest uncensored measurement (`6.9 µg/L`) lies well above `0.10`.
   - Converted extreme anomalous outliers and ambiguous `<x`/`>x` censored strings to `NaN` across 13 numerical variables (`colif_fecales_ufc_100ml > 2,000,000`, `escher_coli_ufc_100ml > 125,000`, `enteroc_ufc_100ml > 25,000`, `nitrato_mg_l > 25`, `nh4_mg_l > 25`, `p_total_l_mg_l > 5`, `fosf_ortofos_mg_l > 2`, `dbo_mg_l > 25`, `dqo_mg_l > 150`, `turbiedad_ntu > 300`, `cr_total_mg_l > 40`, `clorofila_a_ug_l > 4000`, `microcistina_ug_l > 2`).
3. **Row filtering (613 → 509 rows):**
   - Removed **89 rows** where all continuous physicochemical and binary visual measurements were null (eliminating all 23 duplicate empty rows).
   - Removed **15 rows** with null `ica` values, leaving **509 curated records**.
4. **Column filtering (45 → 24 columns):**
   - Dropped **16 non-predictive, redundant, or leaky columns**: `calidad_de_agua` (deterministic discretization of `ica`, excluded to prevent target leakage), `orden`, `sitios`, `sitio`, `gobierno_local` (redundant with `codigo`), `fecha` (single date per seasonal campaign, redundant with `campaña` and `año`), `latitud` and `longitud` (scope restricted to fixed coastal stations), `Actividad_principal`, and the 7 unquantified `0`–`7` economic sector rankings.
   - Dropped **5 columns exceeding 40% missing values** after `<LOQ` conversion: `dqo_mg_l` (~63% missing), `cr_total_mg_l`, `cd_total_mg_l` (~98% missing), `clorofila_a_ug_l`, and `microcistina_ug_l` (~75%+ missing).
5. **Collinearity branching (Dataset A vs. Dataset B):**
   - **Dataset A:** Keeps all 23 curated predictors plus `ica`.
   - **Dataset B:** Removes numerical features with pairwise Pearson correlation $|r| > 0.85$, dropping `Personas_con_cloacas` (strongly collinear with `Poblacion_partido`) to leave 22 predictors plus `ica`.
6. **Train/test split prior to statistical fitting:**
   - Partitioned both Dataset A and Dataset B into **80% training (407 rows)** and **20% test (102 rows)** with `random_seed=42`. All subsequent imputers, encoders, and scalers fit exclusively on the training partition.
7. **Numerical and categorical imputation:**
   - Compared `KNNImputer` ($k=3$ and $k=7$) against `IterativeImputer` (Bayesian Ridge) on the training split. Discarded Bayesian Ridge because it imputed negative values for strictly non-negative chemical concentrations, and selected **`KNNImputer(n_neighbors=7)`** for preserving empirical distributions.
   - Imputed missing `año` and `campaña` values using the training mode (`SimpleImputer(strategy='most_frequent')`) and cast `año` to numeric.
8. **Categorical encoding and feature scaling:**
   - Applied **One-Hot Encoding** (`drop='first'`) to `campaña` (`campaña_otoño`, `campaña_primavera`, `campaña_verano`) and **Ordinal Encoding** to `codigo`, producing **25 predictors in Dataset A** and **24 predictors in Dataset B** with zero missing values and zero duplicate feature vectors.
   - Generated **Min-Max normalized** (`norm` / `scaled`) and **Z-score standardized** (`std`) versions of each split, producing four modeling datasets: `A_std`, `A_scaled`, `B_std`, and `B_scaled`.

---

### 3. Supervised regression modeling and evaluation (`TP3`)

Notebooks: `TP3/TP3.ipynb`, `TP3/optimizacion_hiperparametros.ipynb`, `TP3/evaluacion_modelos.ipynb`

Five regression families were tuned across all four dataset variants (`A_std`, `A_scaled`, `B_std`, `B_scaled`) via randomized search (up to 20 hyperparameter combinations per configuration), optimizing for validation **RMSE**:

| Model family | Implementation | Hyperparameter search space |
| :--- | :--- | :--- |
| **Polynomial Regression (Baseline)** | `PolynomialFeatures` + `LinearRegression` | `degree`: `1`–`2`; `interaction_only`: `True, False`; `include_bias`: `True, False`; `positive`: `True, False` |
| **Polynomial Regression + LASSO** | `PolynomialFeatures` + `Lasso` | `degree`: `1`–`5`; `interaction_only`: `True, False`; `include_bias`: `True, False`; `positive`: `True, False`; `alpha`: $10^{-4}$ to $10^{4}$ |
| **Random Forest** | `RandomForestRegressor` | `n_estimators`: `100, 500, 800`; `max_depth`: `None, 5, 10`; `min_samples_split`: `2, 5, 10` |
| **Gradient Boosting (XGBoost)** | `XGBRegressor` | `n_estimators`: `100, 200, 300`; `max_depth`: `3, 5, 7, 9`; `learning_rate`: `0.01, 0.05, 0.1, 0.2`; `subsample`: `0.6, 0.8, 1.0`; `colsample_bytree`: `0.6, 0.8, 1.0`; `reg_alpha`: `0, 0.1, 1, 10`; `reg_lambda`: `1, 10, 50` |
| **Neural Network (MLP)** | `MLPRegressor` | `hidden_layer_sizes`: `(32,)`, `(64,)`, `(64, 32)`, `(64, 32, 16)`, `(128, 64, 32)`, `(128, 64, 32, 16)`; `activation`: `relu`; `solver`: `adam` |

#### Model comparison results

The table below reports the best configuration for each model family evaluated on the held-out test set (102 samples), sorted by `RMSE_test` (`TP3/evaluation_results/model_evaluation_summary.csv`):

| Model (best variant) | Dataset | Optimal hyperparameters | `MAE_train` | `MAE_test` | `RMSE_train` | `RMSE_test` | `R2_train` | `R2_test` | `gen_gap_rmse` | `rel_gap_rmse` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XGBoost_A_std`** | `A_std` | `n_estimators=100`, `max_depth=7`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=1.0`, `reg_alpha=0.1`, `reg_lambda=1` | 0.1632 | **4.2455** | 0.2401 | **6.3140** | 0.9995 | **0.7090** | 6.0739 | 25.2934 |
| **`RandomForest_B_std`** | `B_std` | `n_estimators=800`, `max_depth=None`, `min_samples_split=2` | 1.7173 | 4.7272 | 2.5807 | 6.9578 | 0.9456 | 0.6467 | 4.3771 | 1.6961 |
| **`LASSO_A_std`** | `A_std` | `degree=1`, `interaction_only=True`, `include_bias=True`, `positive=False`, `alpha=0.1` | 6.5271 | 7.2132 | 8.9679 | 10.3910 | 0.3428 | 0.2120 | 1.4231 | 0.1587 |
| **`Regresor_Polinomico_A_std`** *(baseline)* | `A_std` | `degree=1`, `interaction_only=True`, `include_bias=True`, `positive=False` | 6.5465 | 7.3596 | 8.9047 | 10.4708 | 0.3520 | 0.1998 | 1.5661 | 0.1759 |
| **`Neural_Network_A_std`** | `A_std` | `hidden_layer_sizes=(64,)`, `activation='relu'`, `solver='adam'` | 7.9279 | 7.6991 | 10.0553 | 10.5805 | 0.1738 | 0.1830 | 0.5253 | 0.0522 |

Parity and residual diagnostic plots for each top model are stored in `TP3/evaluation_results/`. After model selection, the winning `XGBoost` specification was retrained on the full standardized Dataset A (509 records) in `TP3/testing/XGBoost/XGBoost_train_best_model.ipynb` and exported to `TP3/models/xgboost_final_A.joblib`.

---

### 4. Complementary satellite remote sensing study (`NDCI`)

Notebook: `TP3/TP3_MMFE_COMPLEMENTARIO.ipynb`  
Merged dataset: `TP3/datos_satelitales/ndci_variables_unido.csv`

Because `clorofila_a_ug_l` exceeded the 40% missingness threshold in the main tabular pipeline (336 of 613 entries were null, text-corrupted, or `<LOQ` censored), a dedicated remote sensing workflow evaluated Sentinel-2 imagery as an operational proxy:

1. **In-situ chlorophyll-a stratification:** Filtering out 336 incomplete/censored entries left 277 numeric measurements. Excluding 23 exact-zero entries and 39 extreme bloom/error records (`100`–`6410 µg/L`, concentrated in winter 2022) yielded **215 records** within the `0`–`100 µg/L` environmental reference range (`116` oligotrophic/good-quality samples in `0`–`5 µg/L` and `99` samples in `5`–`100 µg/L`).
2. **Coordinate repair and Sentinel-2 matching:** Repaired malformed decimal coordinates (e.g., `-34.662.789` → `-34.662789`) and normalized dates. Queried `COPERNICUS/S2_SR_HARMONIZED` scenes (Sen2Cor atmospheric correction with `s2cloudless` and `SCL` cloud masking at 30 m resolution) within a **$\pm 7$-day window** around each sampling date to compute $\text{NDCI} = (B5 - B4) / (B5 + B4)$, producing **85 spatiotemporally matched chlorophyll–NDCI pairs** and **184 unified records** pairing valid `NDCI` with field `turbiedad_ntu` and `tem_agua`.
3. **Field calibration with Random Forest:** Direct bivariate correlation between field chlorophyll-a and satellite `NDCI` was weak (degree-2 polynomial $R^2 = 0.080$) due to differing optical/laboratory measurement scales and non-uniform field sampling. However, a Random Forest Regressor predicting field chlorophyll-a from `NDCI` alongside seasonal and physical covariates achieved **$R^2 = 0.813$**. Feature importance ranked cyclical seasonality (`doy_cos`: `0.237`), satellite `ndci_val` (`0.182`), and water temperature (`tem_agua`: `0.177`) as the dominant predictors, followed by `longitud` (`0.108`), `doy_sin` (`0.105`), `latitud` (`0.095`), and `turbiedad_ntu` (`0.076`).
4. **Adapted satellite ICA-NSF index (2021–2024):** Constructed a three-parameter adaptation of the National Sanitation Foundation Water Quality Index weighting piecewise `0`–`100` sub-indices for **`NDCI` (50%)**, **`turbiedad_ntu` (30%)**, and **`tem_agua` (20%)**, classified on the direct-contact recreational aptitude scale (*Apta*: `95`–`100`, *Levemente deteriorada*: `80`–`94`, *Deteriorada*: `65`–`79`, *Muy deteriorada*: `45`–`64`, *Extremadamente deteriorada*: `0`–`44`). Spatial mapping across the 184 coastal observations found **zero sites classified as *Apta*** in any year and revealed progressive coastal degradation from 2021 (predominantly *Levemente deteriorada* and *Deteriorada*) through 2022–2024 (widespread *Deteriorada* and *Muy deteriorada* stretches, particularly toward the southern coastline).

---

## Repository structure

```text
ica-water-quality-ml/
├── TP1/
│   └── M07_TP1.ipynb                                  # Deliverable 1: Exploratory data analysis and initial GEE inspection
├── TP2/                                               # Initial Deliverable 2 iteration
├── TP2_version_3_con_correcciones_obligatorias/       # Final Deliverable 2: Curated datasets and modular preprocessing
│   ├── TP2_mentoria.ipynb                             # Main curation, split, imputation, encoding, and scaling notebook
│   ├── TP2_version_para_diapositivas.ipynb            # Presentation summary notebook
│   ├── aguas_limpias_curacion_final.csv               # Curated dataset prior to A/B split (509 rows, 24 columns)
│   ├── A_sets/                                        # Full-feature train/test splits (norm and std, 25 predictors)
│   ├── B_sets/                                        # Collinearity-pruned train/test splits (norm and std, 24 predictors)
│   └── tp2_utils/                                     # Reusable Python package for cleaning, classification, and imputation
├── TP3/                                               # Deliverable 3: Regression modeling, evaluation, and satellite study
│   ├── TP3.ipynb                                      # Main modeling report, theory, metrics, and final conclusions
│   ├── optimizacion_hiperparametros.ipynb             # Randomized hyperparameter search across models and datasets
│   ├── evaluacion_modelos.ipynb                       # Train/test evaluation, generalization gap analysis, and diagnostic plots
│   ├── TP3_MMFE_COMPLEMENTARIO.ipynb                  # Complementary Sentinel-2 NDCI calibration and adapted ICA-NSF mapping
│   ├── Estructura del analisis.pdf                    # Flowchart of the chlorophyll-a and Sentinel-2 NDCI data funnel
│   ├── A_sets/ & B_sets/                              # Input modeling splits imported from TP2
│   ├── datos_satelitales/ndci_variables_unido.csv     # Unified field + Sentinel-2 NDCI dataset
│   ├── evaluation_results/                            # model_evaluation_summary.csv, parity plots, and residual plots
│   ├── models/                                        # Serialized .joblib models for all 4 dataset variants + xgboost_final_A.joblib
│   └── testing/XGBoost/                               # Scripts for full-dataset retraining and testing of the final XGBoost model
├── draft/                                             # Early exploratory notebooks and working drafts
└── requirements.txt                                   # Base Python dependencies
```

---

## Reproduce the environment and workflows

1. Create and activate a Python 3.11 Conda environment:
   ```bash
   conda create -n diplodatos_M07_G02 python=3.11 -y
   conda activate diplodatos_M07_G02
   ```
2. Install the core data analysis, machine learning, and geospatial packages:
   ```bash
   pip install -r requirements.txt scikit-learn xgboost joblib jupyter geemap earthengine-api
   ```
3. *(Optional)* Authenticate Google Earth Engine before running the Sentinel-2 sections of `TP1/M07_TP1.ipynb` or `TP3/TP3_MMFE_COMPLEMENTARIO.ipynb`:
   ```bash
   earthengine authenticate
   ```
4. Run the notebooks in pipeline order:
   - Execute `TP1/M07_TP1.ipynb` to reproduce the exploratory data audit.
   - Execute `TP2_version_3_con_correcciones_obligatorias/TP2_mentoria.ipynb` from its directory to regenerate the curated `A_sets/` and `B_sets/` splits.
   - Execute `TP3/optimizacion_hiperparametros.ipynb`, `TP3/evaluacion_modelos.ipynb`, and `TP3/TP3.ipynb` to reproduce hyperparameter tuning, evaluation metrics, diagnostic plots, and final results.
   - Execute `TP3/TP3_MMFE_COMPLEMENTARIO.ipynb` to reproduce the Sentinel-2 `NDCI` extraction and adapted `ICA-NSF` spatial maps.

---

## Final conclusions

1. **Tree-based ensembles clearly outperform linear and neural models for `ica` prediction:** `XGBoost_A_std` achieved the best held-out test performance (`RMSE_test = 6.3140`, `MAE_test = 4.2455`, `R2_test = 0.7090`), explaining **70.9% of the variance** in the Water Quality Index across coastal stations. `RandomForest_B_std` ranked second (`RMSE_test = 6.9578`, `MAE_test = 4.7272`, `R2_test = 0.6467`). Both ensembles capture nonlinear thresholds and interactions among microbiological counts, dissolved oxygen, nutrients, and seasonal indicators that linear models miss.
2. **Predictive accuracy versus generalization stability:** Although `XGBoost_A_std` delivers the lowest test error, its deep trees (`max_depth=7`) nearly memorize the 407 training samples (`R2_train = 0.9995`, `RMSE_train = 0.2401`), producing a large relative generalization gap (`rel_gap_rmse = 25.29`). `RandomForest_B_std` exhibits a much smaller relative generalization gap (`1.70`, with `RMSE_train = 2.5807` vs. `RMSE_test = 6.9578`), making it a strong, stable alternative when variance control is prioritized.
3. **Limitations of polynomial and neural architectures on small tabular data:** Degree-1 Polynomial OLS (`R2_test = 0.1998`), LASSO (`R2_test = 0.2120`), and `MLPRegressor` (`R2_test = 0.1830`) severely underfit the target (`RMSE_test > 10.39`). Higher-degree polynomial expansions incur combinatorial feature growth and memory bottlenecks on 25 predictors, while multi-layer perceptrons lack sufficient sample volume (`n = 407` training records) to learn generalizable representations.
4. **Effect of feature scaling and collinearity pruning:** Z-score standardization (`std`) matched or outperformed Min-Max scaling across every model family's best configuration. Removing `Personas_con_cloacas` ($|r| > 0.85$ with `Poblacion_partido` in Dataset B) improved Random Forest test accuracy, whereas `XGBoost` achieved better results retaining all 25 predictors (Dataset A) under $L_1$/$L_2$ leaf regularization (`reg_alpha=0.1`, `reg_lambda=1`).
5. **Operational value of Sentinel-2 `NDCI` and data quality takeaways:** When laboratory chlorophyll-a records are missing or censored below `<LOQ`, Sentinel-2 `NDCI` combined with water temperature, turbidity, and cyclical day-of-year features predicts field chlorophyll-a dynamics effectively ($R^2 = 0.813$ via Random Forest) and enables continuous spatial monitoring through an adapted `ICA-NSF` index. Across both tracks, field data quality remains the primary bottleneck: standardizing laboratory `<LOQ` reporting thresholds, enforcing coordinate/date validation at ingestion, and maintaining consistent sampling schedules across stations are essential to reduce reliance on row/column pruning and improve future predictive ceiling.
