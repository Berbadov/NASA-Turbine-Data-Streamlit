import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Turbofan Failure Warning", layout="wide")

WINDOW = 30
SENSORS = {
    "T2": "Fan inlet temperature (°R)", "T24": "LPC outlet temperature (°R)",
    "T30": "HPC outlet temperature (°R)", "T50": "LPT outlet temperature (°R)",
    "P2": "Fan inlet pressure (psia)", "P15": "Bypass-duct pressure (psia)",
    "P30": "HPC outlet pressure (psia)", "Nf": "Physical fan speed (rpm)",
    "Nc": "Physical core speed (rpm)", "epr": "Engine pressure ratio (P50/P2)",
    "Ps30": "HPC outlet static pressure (psia)", "phi": "Fuel flow / Ps30 (pps/psi)",
    "NRf": "Corrected fan speed (rpm)", "NRc": "Corrected core speed (rpm)",
    "BPR": "Bypass ratio", "farB": "Burner fuel-air ratio", "htBleed": "Bleed enthalpy",
    "Nf_dmd": "Demanded fan speed (rpm)", "PCNfR_dmd": "Demanded corrected fan speed (rpm)",
    "W31": "HPT coolant bleed (lbm/s)", "W32": "LPT coolant bleed (lbm/s)",
}
CLASSES = ["healthy", f"fail ≤ {WINDOW} cycles"]
MODEL_URL = "https://sketchfab.com/3d-models/jet-engine-turbofan-assembly-solidworks-5283cbda1ea2491fb7c8aa04a54ff65e"
ENGINE_GIF_URL = "https://i0.wp.com/gregbrownflyingcarpet.com/wp-content/uploads/2009/03/TurbEng-enlarged.gif?ssl=1"
DATA_URL = "https://www.kaggle.com/datasets/behrad3d/nasa-cmaps"
NASA_URL = "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/"


@st.cache_data
def load_data():
    df = pd.read_csv("data/train_FD004.csv")
    life = df.groupby("unit_number")["time_cycles"].transform("max")
    df["RUL"] = life - df["time_cycles"]
    df["fail_soon"] = (df["RUL"] <= WINDOW).astype(int)
    # the 6 flight conditions are fixed altitude levels (in 1000 ft), so this binning is domain-based
    df["condition"] = "Alt " + df["setting_1"].round().astype(int).astype(str) + "k ft"
    return df


@st.cache_data
def split_engines(df):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df["unit_number"]))
    return df.iloc[train_idx], df.iloc[test_idx]


def make_model(num_cols, cat_cols):
    prep = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced",
                                random_state=42, n_jobs=-1)
    return Pipeline([("prep", prep), ("rf", rf)])


@st.cache_resource
def train(num_cols, cat_cols):
    tr, te = split_engines(df)
    cols = list(cat_cols) + list(num_cols)
    model = make_model(list(num_cols), list(cat_cols)).fit(tr[cols], tr["fail_soon"])
    pred = model.predict(te[cols])
    return model, accuracy_score(te["fail_soon"], pred), pred


df = load_data()
train_df, test_df = split_engines(df)
const_cols = [c for c in SENSORS if train_df[c].std() < 1e-6]
NUM = tuple(c for c in SENSORS if c not in const_cols)
CAT = ("condition",)
model, acc, test_pred = train(NUM, CAT)

st.sidebar.header("Model performance (test set)")
st.sidebar.metric("Accuracy", f"{acc:.2%}")
st.sidebar.metric("Error rate", f"{1 - acc:.2%}")
st.sidebar.caption(f"Random Forest, tested on {test_df['unit_number'].nunique()} engines "
                   f"({len(test_df):,} rows) it never saw during training.")

st.title("Will this jet engine fail within the next 30 flights?")
tabs = st.tabs(["Introduction", "1 · Data Overview", "2 · Visualization", "3 · Pre-processing",
                "4 · Feature Importance", "5 · Model", "6 · Predict"])

with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        # embed code from Sketchfab's "Embed" button
        components.iframe(MODEL_URL.replace("3d-models/jet-engine-turbofan-assembly-solidworks-", "models/") + "/embed?autostart=1",
                          height=460)
        st.caption(f"3D model: [\"Jet engine turbofan assembly\"]({MODEL_URL})"
                   "Drag to rotate, scroll to zoom.")
    with c2:
        st.subheader("Engine in motion")
        components.html(
            f'<img src="{ENGINE_GIF_URL}" alt="Animated diagram of a working turbine engine" '
            'style="display:block;width:100%;height:auto;">',
            height=190,
        )
        st.caption("Animation: [Greg Brown's Flying Carpet](https://gregbrownflyingcarpet.com/2009/03/13/how-jet-engines-work/)")
        st.subheader("How a turbine engine works")
        st.markdown("""
A turbine engine takes air in at the front and pushes it out of the back at much higher pressure and speed.
The air thrown out of the back is what makes **thrust**.

1. **Fan / intake**: sucks in a large mass of air. In a turbofan most of it bypasses the core and gives most of the thrust.
2. **Compressor (LPC → HPC)**: squeezes the core air to a very high pressure.
3. **Combustor**: fuel is burned in the compressed air, so the gas gets very hot.
4. **Turbine (HPT → LPT)**: the hot gas spins the turbines, which drive the compressor and fan on shared shafts (*spools*).
5. **Nozzle**: the gas leaves at high speed → thrust.

So the most important parts are easy to spot:
- It doesn't take in air → **no thrust** (Fan failure)
- The air inside is not compressed → **no thrust** (HPC failure)
""")
    st.subheader("My notes on the dataset")
    st.markdown("""
- The data is **NASA C-MAPSS** run-to-failure data from simulated turbofan engines, and the sensors contain noise.
- Every engine starts healthy, develops a fault at some point and the fault grows until the engine **fails**.
- The subsets are called **FD** (Fault Data), and each number adds complexity:
""")
    st.table(pd.DataFrame({
        "Subset": ["FD001", "FD002", "FD003", "FD004"],
        "Complexity": ["Low", "Medium-High", "Medium", "High"],
        "Operating conditions": ["1 (sea level)", "6", "1 (sea level)", "6"],
        "Fault modes": ["1 (HPC)", "1 (HPC)", "2 (HPC, Fan)", "2 (HPC, Fan)"],
    }).set_index("Subset"))
    st.markdown("""
- The original challenge is to predict the Remaining Useful Life (RUL). In my notebook a Random Forest regressor got about **17 cycles RMSE** on FD001.
- For this classification app I use **FD004**, the hardest subset (6 flight conditions, 2 fault modes). I turn RUL into a yes/no
  maintenance question: *will this engine fail within the next 30 cycles?*
""")

with tabs[1]:
    st.header("Data Overview")
    st.markdown(f"""
**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation, subset FD004 (Saxena & Goebel, NASA Ames Prognostics Center of Excellence).
Source: [Kaggle mirror]({DATA_URL}), original: [NASA PCoE Data Repository]({NASA_URL}).

**Why it matters today:** unplanned engine removals are among the biggest costs in aviation, and grounding a plane
too early wastes useful engine life. *Predictive maintenance* uses sensor streams to plan work just in time.
This makes flying safer, cuts cost and saves the CO₂ of spare parts and ferry flights. Airlines, MRO shops and engine makers
could use a classifier like this as an early warning.

**What a row is:** one engine at the end of one flight cycle: its flight condition plus 21 sensor readings.

**Target:** `fail_soon` = 1 if the engine fails within {WINDOW} cycles (RUL ≤ {WINDOW}), otherwise 0.
It is computed from the run-to-failure history and is **not** used as an input.

**Predictors:** `condition` (categorical, 6 flight conditions) + the sensor readings (numeric).
`unit_number`, `time_cycles` and `RUL` are not predictors (they are an ID or come from the target).
""")
    st.dataframe(df.head(20), use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Engines", df["unit_number"].nunique())
    c1, c2 = st.columns([1, 3])
    c1.write("**Data types**")
    c1.dataframe(df.dtypes.astype(str).rename("dtype"), use_container_width=True)
    c2.write("**Summary (describe)**")
    c2.dataframe(df.describe().T.round(3), use_container_width=True)
    st.dataframe(pd.DataFrame({"sensor": SENSORS.keys(), "meaning": SENSORS.values()}).set_index("sensor").T,
                 use_container_width=True)

    st.subheader("Class distribution")
    c1, c2 = st.columns([2, 3])
    counts = df["fail_soon"].value_counts().sort_index().rename(index=dict(enumerate(CLASSES)))
    c1.dataframe(counts.to_frame("rows").assign(share=lambda d: (d["rows"] / d["rows"].sum()).round(3)))
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(counts.index, counts.values, color=["#4c72b0", "#c44e52"])
    ax.set(title="Target class distribution", ylabel="Rows")
    c2.pyplot(fig)
    c1.info("The data is imbalanced: only ~12% of rows are 'fail soon', because every engine spends most of its life healthy. "
            "Accuracy alone can look high, so the model tab also shows recall for the failure class.")

with tabs[2]:
    st.header("Data Visualization")
    sample = df.sample(8000, random_state=42)
    cond = st.selectbox("Flight condition (sensor levels depend strongly on it)",
                        ["All"] + sorted(df["condition"].unique()), index=1)
    view = sample if cond == "All" else sample[sample["condition"] == cond]
    view = view.assign(cls=view["fail_soon"].map(dict(enumerate(CLASSES))))

    c1, c2 = st.columns([3, 2])
    col = c1.selectbox("Histogram variable", NUM, index=NUM.index("T50"))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.histplot(view, x=col, hue="cls", bins=40, stat="density", common_norm=False, ax=ax)
    ax.set(title=f"Distribution of {col} by class", xlabel=f"{col}: {SENSORS[col]}")
    c1.pyplot(fig)
    med = view.groupby("fail_soon")[col].median()
    c2.markdown(f"""
**What it shows:** the distribution of **{col}** ({SENSORS[col]}) for healthy rows and for rows within {WINDOW} cycles of failure.

**Observation:** the median is {med.get(0, np.nan):.2f} for healthy and {med.get(1, np.nan):.2f} for fail-soon rows.
With *All* conditions the histogram has several separate peaks, one per flight condition. Inside one condition the
failing engines move to one side (for example T50 runs hotter).

**Meaning:** the shift is real but the classes overlap, so one sensor is not enough. The model must
combine sensors **and** know the flight condition.
""")

    c1, c2 = st.columns([3, 2])
    col_b = c1.selectbox("Box plot variable", NUM, index=NUM.index("Ps30"))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.boxplot(view, x="cls", y=col_b, ax=ax)
    ax.set(title=f"{col_b} across target classes", xlabel="Class", ylabel=f"{col_b}: {SENSORS[col_b]}")
    c1.pyplot(fig)
    c2.markdown(f"""
**What it shows:** the spread of **{col_b}** in each class (box = middle 50 %, dots = outliers).

**Observation:** for degradation sensors like Ps30, T50 and BPR the fail-soon box sits higher (or lower) than the healthy box,
and many "outliers" belong to the fail-soon class.

**Meaning:** these extreme values are the failure signal, not noise, so they are **kept** (see Tab 3).
""")

    c1, c2 = st.columns([3, 2])
    xs = c1.selectbox("Scatter x", NUM, index=NUM.index("T50"))
    ys = c1.selectbox("Scatter y", NUM, index=NUM.index("Ps30"))
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(view, x=xs, y=ys, hue="cls", s=10, alpha=0.5, ax=ax)
    ax.set(title=f"{ys} vs {xs} coloured by class", xlabel=xs, ylabel=ys)
    c1.pyplot(fig)
    c2.markdown(f"""
**What it shows:** every dot is one engine cycle, placed by **{xs}** and **{ys}** and coloured by class.

**Observation:** inside one flight condition the fail-soon points gather in one corner (hotter, higher pressure).
With *All* conditions you see 6 separate clouds instead.

**Meaning:** the classes separate better in two dimensions than in one, and the boundary is not a straight line.
This suits a tree-based model such as Random Forest.
""")

with tabs[3]:
    st.header("Data Pre-processing")
    st.caption("These steps are demonstrated here on the data. Every step the model learns from is fitted on the training engines only, inside the Pipeline (Tab 5).")

    st.subheader("1 · Missing values")
    st.write(f"Total missing values: **{int(df.isna().sum().sum())}**. The dataset has **no missing values**, so no imputation is needed.")

    st.subheader("2 · Constant / uninformative columns")
    stds = train_df[list(SENSORS)].std().rename("std (training set)").to_frame()
    st.dataframe(stds.T.round(4), use_container_width=True)
    if const_cols:
        st.write(f"Removed (std ≈ 0 on the training set): {const_cols}")
    else:
        st.write("Unlike FD001, no sensor is constant in FD004, because the 6 flight conditions make every sensor move. All 21 sensors are kept.")
    st.write("The three raw `setting_*` columns are replaced by the categorical `condition` (step 3), because together they only "
             "describe which of the 6 flight conditions the engine is in.")

    st.subheader("3 · Encoding the flight condition (one-hot)")
    c1, c2 = st.columns(2)
    demo = df[["setting_1", "setting_2", "setting_3", "condition"]].drop_duplicates("condition").sort_values("setting_1")
    c1.write("**Before**: raw settings → condition label (fixed altitude levels, so no data-driven bin edges)")
    c1.dataframe(demo, hide_index=True)
    c2.write("**After**: one-hot columns (the encoder is fitted on the training set, with handle_unknown='ignore')")
    c2.dataframe(pd.get_dummies(demo["condition"], dtype=int).set_index(demo["condition"]))
    st.write("**Why:** the condition is categorical, and a model needs numbers. One-hot encoding avoids a fake order between conditions.")

    st.subheader("4 · Outliers: noise or failure signal?")
    c1, c2 = st.columns([3, 2])
    life_frac = df["time_cycles"] / df.groupby("unit_number")["time_cycles"].transform("max")
    z = df.groupby("condition")[list(NUM)].transform(lambda s: (s - s.mean()) / s.std())
    is_out = (z.abs() > 3).any(axis=1)
    rate = is_out.groupby(pd.cut(life_frac, np.linspace(0, 1, 11)), observed=False).mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar([f"{int(i * 10 + 10)}%" for i in range(10)], rate.values,
           color=["#c44e52" if i >= 8 else "#999" for i in range(10)])
    ax.set(title="Share of rows with an outlier (|z| > 3 within condition) by life stage",
           xlabel="Engine life used", ylabel="Outlier share")
    c1.pyplot(fig)
    c2.write(f"Rows with an outlier: **{is_out.mean():.1%}**. The outliers pile up in the **last 10–20 % of engine life**, "
             "so they are the failure progression, not sensor glitches. **Decision: keep them.** "
             "Removing them would remove exactly the rows we want to detect.")

    st.subheader("5 · Correlation analysis")
    c1, c2 = st.columns([3, 2])
    corr = df[list(NUM)].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation heatmap of sensors (all data)")
    c1.pyplot(fig)
    pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().dropna().sort_values(key=abs, ascending=False)
    c2.write("**Strongest pairs:**")
    c2.dataframe(pairs.head(10).round(3).rename("r"))
    c2.write("Many sensor pairs are very strongly correlated (about 40 % of pairs have |r| > 0.9). They follow the flight condition (altitude and Mach change "
             "temperatures, pressures and speeds together), so many are redundant. Random Forest copes with redundant inputs, "
             "so they are kept. PCA was tested in my notebook and gave no improvement, so it is not used.")

    st.subheader("6 · Scale check & normalization decision")
    c1, c2 = st.columns([3, 2])
    rng = df[list(NUM)].agg(["min", "max"]).T
    c1.dataframe(rng.assign(range=rng["max"] - rng["min"]).round(3), use_container_width=True)
    c2.write("The ranges are very different, from BPR/farB (~0.01–10) to Nc/NRc (~8000–9200 rpm). "
             "This would matter for kNN, which is distance-based. **Decision: no normalization**, because the model is a "
             "**Random Forest**. Trees split on one feature at a time with thresholds, so the scale has no effect on them.")

with tabs[4]:
    st.header("Feature Importance & Selection")
    st.write("Technique 1: **Random Forest feature importance** (fits our model, works for numeric and one-hot columns). "
             "Technique 2: **correlation coefficient** of each sensor with the target. Both are computed on the **training set only**.")
    names = model.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    imp = pd.Series(model.named_steps["rf"].feature_importances_, index=names).sort_values(ascending=False)
    cor = train_df[list(NUM)].corrwith(train_df["fail_soon"]).sort_values(key=abs, ascending=False)

    c1, c2 = st.columns(2)
    c1.dataframe(imp.round(4).rename("importance"), height=300)
    fig, ax = plt.subplots(figsize=(6, 6))
    imp.sort_values().plot.barh(ax=ax, color="#4c72b0")
    ax.set(title="Random Forest importance (training set)", xlabel="Mean decrease in impurity")
    c1.pyplot(fig)
    c2.dataframe(cor.round(4).rename("corr with fail_soon"), height=300)
    fig, ax = plt.subplots(figsize=(6, 6))
    cor.sort_values(key=abs).plot.barh(ax=ax, color=np.where(cor.sort_values(key=abs) > 0, "#c44e52", "#4c72b0"))
    ax.set(title="Correlation with target (training set)", xlabel="Pearson r")
    c2.pyplot(fig)

    top4 = ", ".join(f"**{f}** ({SENSORS.get(f, 'flight condition').split(' (')[0].lower()})" for f in imp.index[:4])
    low3 = ", ".join(imp.index[-3:])
    st.markdown(f"""
**Interpretation:** the most important inputs are {top4}. Fan / core speeds, bypass ratio and HPC / turbine pressures and
temperatures drift when the **fan or the high-pressure compressor** degrades. These are exactly the two fault modes of FD004,
and they match the shifts seen in the Tab 2 box plots. The least important inputs are **{low3}**. They barely change with health,
or (for the one-hot flight conditions) they only help the trees read the other sensors in context.

The plain correlations are all **weak** (largest |r| = {cor.abs().max():.3f}). A sensor's raw level mostly reflects the flight
condition, not the engine's health, so a linear one-variable measure misses most of the signal. The two techniques therefore
rank the sensors differently, which is why a non-linear model that combines sensors and condition is used.
""")

    st.subheader("Feature selection: top-k vs all features")
    k = st.slider("Number of top features (by RF importance)", 3, len(NUM), 8)
    top = [f for f in imp.index if f in NUM][:k]
    _, acc_k, _ = train(tuple(top), CAT)
    st.write(f"Top-{k} sensors + condition → test accuracy **{acc_k:.2%}** vs all features **{acc:.2%}**.")
    st.caption("All features are kept for the final model. Removing sensors gives little or no gain, and the forest handles redundancy.")

with tabs[5]:
    st.header("Classification Model: Random Forest")
    st.markdown(f"""
**Train/test split:** 80/20 **by engine** (`GroupShuffleSplit`, `random_state=42`): {train_df['unit_number'].nunique()} engines for training,
{test_df['unit_number'].nunique()} for testing. A plain row-wise split would put cycle 100 of an engine in training and cycle 101 in
testing. Those rows are almost identical, so the model would just remember them: that is **leakage**. Splitting by engine tests the model on engines it has never seen.

**Why Random Forest:** the sensor-condition relationship is non-linear and the sensors are highly redundant. A forest handles both,
needs no scaling (see the Tab 3 decision), is robust to the kept outliers and gives feature importances. `class_weight='balanced'`
makes the rare failure class count more.

**Pipeline (no leakage):** `ColumnTransformer(OneHotEncoder(handle_unknown='ignore') on condition, passthrough sensors)` →
`RandomForestClassifier(n_estimators=100, max_depth=12)`. It is fitted on the training engines only. The test set and the user input in Tab 6 go
through the same fitted pipeline.
""")
    c1, c2 = st.columns(2)
    cm = confusion_matrix(test_df["fail_soon"], test_pred)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set(title="Confusion matrix (test set)", xlabel="Predicted", ylabel="True")
    c1.pyplot(fig)
    rep = classification_report(test_df["fail_soon"], test_pred, target_names=CLASSES, output_dict=True)
    c2.dataframe(pd.DataFrame(rep).T.round(3))
    base = 1 - test_df["fail_soon"].mean()
    st.info(f"Honest reading: accuracy is **{acc:.2%}** (error **{1 - acc:.2%}**), but always predicting 'healthy' would already reach "
            f"**{base:.2%}**. The useful number is the **recall of the fail-soon class** ({rep[CLASSES[1]]['recall']:.2%}): "
            "the share of engines close to failure that the model catches.")

with tabs[6]:
    st.header("Make a Prediction")
    st.write("Start from a real row of a test engine and change any value. The input goes through the **same fitted pipeline** "
             "(encoding + Random Forest) as the training data.")
    c1, c2 = st.columns([3, 1])
    with c2:
        st.metric("Model accuracy", f"{acc:.2%}")
        st.metric("Error rate", f"{1 - acc:.2%}")
        st.subheader("Example failure scenarios")
        st.markdown("**High-pressure compressor degradation**  \nExplore combined changes in HPC outlet pressure (`P30`) and temperature (`T30`).")
        st.markdown("**Fan degradation**  \nExplore combined changes in fan speed (`Nf`) and bypass ratio (`BPR`).")
        st.caption("These examples reflect FD004's two simulated fault modes. The model combines all sensor values with flight condition; changing one sensor alone does not guarantee a failure prediction.")
    with c1:
        ex = st.radio("Start from", ["a healthy test engine", "a test engine close to failure"], horizontal=True)
        pool = test_df[test_df["fail_soon"] == (1 if "close" in ex else 0)]
        row = pool.sample(1, random_state=7).iloc[0]
        with st.form("predict"):
            conds = sorted(df["condition"].unique())
            cond_in = st.selectbox("Flight condition", conds, index=conds.index(row["condition"]), key=f"c_{ex}")
            cols = st.columns(4)
            vals = {s: cols[i % 4].number_input(s, value=float(row[s]), format="%.4f", help=SENSORS[s], key=f"{s}_{ex}")
                    for i, s in enumerate(NUM)}
            go = st.form_submit_button("Predict", type="primary")
        if go:
            x = pd.DataFrame([{"condition": cond_in, **vals}])
            proba = model.predict_proba(x)[0]
            label = int(proba[1] >= 0.5)
            (st.error if label else st.success)(f"Prediction: **{CLASSES[label]}**")
            st.progress(float(proba[1]), text=f"Probability of failure within {WINDOW} cycles: {proba[1]:.1%}")
            st.caption(f"Actual RUL of the example row: {int(row['RUL'])} cycles (only true if you left the values unchanged).")
