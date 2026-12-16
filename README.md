# Will this jet engine fail within the next 30 flights?

A Streamlit classification app that predicts whether a turbofan engine will fail within 30 cycles, using NASA C-MAPSS sensor data.

- **Name:** <YOUR NAME SURNAME>
- **Student number:** <STUDENT NUMBER>
- **Live app:** <https://YOUR-APP.streamlit.app>

## Problem
Unplanned engine removals are among the biggest costs in aviation, and replacing parts too early wastes useful engine life.
Predictive maintenance uses sensor data to plan work just in time. This app classifies each engine cycle as
**healthy** or **fail within 30 cycles**, which can work as an early warning for airlines and maintenance shops.

## Dataset
- **Name:** NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set, subset **FD004**
- **Creators:** A. Saxena and K. Goebel, NASA Ames Prognostics Center of Excellence (2008). Public domain (US Government work).
- **Source:** [Kaggle mirror](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) · [NASA PCoE Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
- **File:** `data/train_FD004.csv` (61,249 rows, 249 engines, run to failure)
- **Row:** one engine at the end of one flight cycle
- **Target:** `fail_soon` = 1 if the remaining useful life is ≤ 30 cycles, otherwise 0
- **Predictors:** `condition` (categorical, 6 flight conditions) and 21 sensor readings (numeric)

## App structure
Introduction (3D engine model and notes) → Data Overview → Visualization → Pre-processing → Feature Importance → Model (Random Forest) → Prediction.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## References
- Saxena, A., Goebel, K., Simon, D., Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. PHM 2008.
- NASA C-MAPSS dataset, Kaggle mirror: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps
- 3D model: "Jet engine with two spools" by arnero, Sketchfab, CC BY 4.0: https://sketchfab.com/3d-models/jet-engine-with-two-spools-47756e4d8a1b43188109795177c00e55 (embedded with Sketchfab's embed code)
- scikit-learn documentation (Pipeline, ColumnTransformer, GroupShuffleSplit, RandomForestClassifier): https://scikit-learn.org
- Streamlit documentation: https://docs.streamlit.io

## AI Use Statement
I used **Claude (Anthropic)** to convert my own Colab notebook analysis into this Streamlit app and to check it against the
project instructions. The data exploration, the outlier analysis, the target definition and the model choice come from my notebook.
I reviewed the generated code and compared its results with my notebook.
