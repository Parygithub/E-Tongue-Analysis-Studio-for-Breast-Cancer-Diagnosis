from shiny import App, ui, render, reactive
import numpy as np
import pandas as pd
from io import BytesIO
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from scipy.stats import chi2


FONT_FAMILY = "Arial"
LABEL_SIZE = 14
TICK_SIZE = 11
COHORT_COLORS = ["red", "skyblue"]


# =========================================================
# Helpers
# =========================================================
def make_cohort_color_lookup(labels):
    unique_labels = list(pd.unique(pd.Series(labels).astype(str)))
    preferred = {
        "Cancer": "red",
        "Control": "skyblue",
        "cancer": "red",
        "control": "skyblue",
    }

    color_lookup = {}
    remaining_colors = ["red", "skyblue"]

    for label in unique_labels:
        if label in preferred:
            color_lookup[label] = preferred[label]
        else:
            if remaining_colors:
                color_lookup[label] = remaining_colors.pop(0)
            else:
                color_lookup[label] = plt.cm.tab20(
                    len(color_lookup) / max(len(unique_labels) - 1, 1)
                )

    return color_lookup


def adjust_concentration(
    biomarker_range,
    creatinine_samples,
    n_samples,
    initial_creatinine_concentration,
):
    base_samples = np.random.uniform(biomarker_range[0], biomarker_range[1], n_samples)
    scaling_factors = creatinine_samples / initial_creatinine_concentration
    adjusted_samples = base_samples * scaling_factors

    spread = adjusted_samples.max() - adjusted_samples.min()
    if np.isclose(spread, 0):
        return np.full(n_samples, np.mean(biomarker_range))

    adjusted_samples = biomarker_range[0] + (
        (adjusted_samples - adjusted_samples.min())
        * (biomarker_range[1] - biomarker_range[0])
        / spread
    )
    return adjusted_samples


def generate_artificial_urine(
    homovanillate_range,
    hydroxyindoleacetate_range,
    dihydroxybenzoate_range,
    creatinine_range,
    initial_creatinine_concentration,
    n_samples,
):
    creatinine_samples = np.random.uniform(
        creatinine_range[0], creatinine_range[1], n_samples
    )

    homovanillate_adjusted = adjust_concentration(
        homovanillate_range,
        creatinine_samples,
        n_samples,
        initial_creatinine_concentration,
    )
    hydroxyindoleacetate_adjusted = adjust_concentration(
        hydroxyindoleacetate_range,
        creatinine_samples,
        n_samples,
        initial_creatinine_concentration,
    )
    dihydroxybenzoate_adjusted = adjust_concentration(
        dihydroxybenzoate_range,
        creatinine_samples,
        n_samples,
        initial_creatinine_concentration,
    )

    data = {
        "Creatinine (mM)": creatinine_samples,
        "Homovanillate (µmol/mmol creatinine)": homovanillate_adjusted,
        "5-Hydroxyindoleacetate (µmol/mmol creatinine)": hydroxyindoleacetate_adjusted,
        "2,5-Dihydroxybenzoate (µmol/mmol creatinine)": dihydroxybenzoate_adjusted,
    }

    return pd.DataFrame(data).round(4)


def read_uploaded_dataset(fileinfo, header=None):
    if not fileinfo:
        return None

    file = fileinfo[0]
    file_path = file["datapath"]
    file_name = file["name"].lower()

    if file_name.endswith(".csv"):
        return pd.read_csv(file_path, header=header)
    if file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        return pd.read_excel(file_path, header=header)

    raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")


def choose_default_column(columns, preferred_names, fallback_index=0):
    if not columns:
        return None

    lower_map = {str(col).strip().lower(): str(col) for col in columns}
    for name in preferred_names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]

    fallback_index = min(max(fallback_index, 0), len(columns) - 1)
    return str(columns[fallback_index])


def parse_sensor_sample(label):
    label = str(label).strip()

    if label == "" or label.lower() == "nan":
        return "UnknownSensor", "UnknownSample"

    for sep in ["-", "_", "|", ":"]:
        if sep in label:
            left, right = label.split(sep, 1)
            sensor = left.strip() if left.strip() else "UnknownSensor"
            sample = right.strip() if right.strip() else label
            return sensor, sample

    return label, label


def extract_cohort_from_name(name, separator="_", token_position=1):
    name = str(name).strip()

    if name == "" or name.lower() == "nan":
        return "Unknown"

    separator = str(separator)
    if separator == "":
        return name

    parts = [part.strip() for part in name.split(separator) if part.strip() != ""]
    if not parts:
        return name

    idx = max(int(token_position) - 1, 0)
    if idx >= len(parts):
        return parts[0]

    return parts[idx]


def extract_signals_from_first_row_labels(df):
    if df is None or df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if df.shape[0] < 2:
        raise ValueError(
            "The uploaded dataset must contain at least 2 rows: "
            "first row for sensor-sample labels and remaining rows for signal values."
        )

    labels = df.iloc[0, :].tolist()
    signal_part = df.iloc[1:, :].reset_index(drop=True)

    sample_order = []
    sensor_order = []
    grouped_signals = {}
    sensor_lengths = {}

    for col_idx, raw_label in enumerate(labels):
        sensor_name, sample_name = parse_sensor_sample(raw_label)

        if sample_name not in grouped_signals:
            grouped_signals[sample_name] = {}
            sample_order.append(sample_name)

        if sensor_name not in sensor_order:
            sensor_order.append(sensor_name)

        signal_values = pd.to_numeric(signal_part.iloc[:, col_idx], errors="coerce")
        signal_values = signal_values.dropna().to_numpy(dtype=float)

        if signal_values.size == 0:
            raise ValueError(
                f"Column {col_idx + 1} ('{raw_label}') does not contain numeric DPV values."
            )

        if sensor_name in grouped_signals[sample_name]:
            raise ValueError(
                f"Duplicate sensor '{sensor_name}' found for sample '{sample_name}'. "
                f"Each sample should have only one column per sensor."
            )

        grouped_signals[sample_name][sensor_name] = signal_values
        sensor_lengths[sensor_name] = max(
            sensor_lengths.get(sensor_name, 0), len(signal_values)
        )

    return grouped_signals, sample_order, sensor_order, sensor_lengths


def apply_fft_to_grouped_signals(grouped_signals, fft_rows=287, keep_values=25):
    if fft_rows < 1:
        raise ValueError("FFT row count must be at least 1.")
    if keep_values < 1:
        raise ValueError("Number of Fourier values to keep must be at least 1.")

    fft_grouped = {}

    for sample_name, sensor_dict in grouped_signals.items():
        fft_grouped[sample_name] = {}

        for sensor_name, signal_values in sensor_dict.items():
            trimmed = np.asarray(
                signal_values[: min(fft_rows, len(signal_values))], dtype=float
            )

            if trimmed.size == 0:
                raise ValueError(
                    f"No usable rows available for FFT in sample '{sample_name}', sensor '{sensor_name}'."
                )

            fourier = np.fft.fft(trimmed)
            kept = np.abs(fourier[: min(keep_values, len(fourier))])

            if kept.size < keep_values:
                kept = np.pad(
                    kept,
                    (0, keep_values - kept.size),
                    mode="constant",
                    constant_values=np.nan,
                )

            fft_grouped[sample_name][sensor_name] = kept

    fft_lengths = {}
    for sensor_dict in fft_grouped.values():
        for sensor_name, values in sensor_dict.items():
            fft_lengths[sensor_name] = len(values)

    return fft_grouped, fft_lengths


def build_pseudo_spectrum_dataframe(
    grouped_signals,
    sample_order,
    sensor_order,
    sensor_lengths,
):
    rows = []
    final_sample_names = []

    column_names = []
    for sensor_name in sensor_order:
        expected_len = sensor_lengths.get(sensor_name, 0)
        for i in range(expected_len):
            column_names.append(f"{sensor_name}_{i + 1}")

    for sample_name in sample_order:
        sensor_dict = grouped_signals.get(sample_name, {})
        row = []

        for sensor_name in sensor_order:
            expected_len = sensor_lengths.get(sensor_name, 0)
            values = sensor_dict.get(sensor_name)

            if values is None:
                row.extend([np.nan] * expected_len)
            else:
                arr = np.asarray(values, dtype=float).flatten()

                if len(arr) < expected_len:
                    arr = np.pad(
                        arr,
                        (0, expected_len - len(arr)),
                        mode="constant",
                        constant_values=np.nan,
                    )
                else:
                    arr = arr[:expected_len]

                row.extend(arr.tolist())

        rows.append(row)
        final_sample_names.append(sample_name)

    result = pd.DataFrame(rows, columns=column_names)
    result.insert(0, "Sample", final_sample_names)
    return result


def preprocess_fft_and_concatenate(df, fft_rows=287, keep_values=25):
    grouped_signals, sample_order, sensor_order, _ = extract_signals_from_first_row_labels(df)
    fft_grouped, fft_lengths = apply_fft_to_grouped_signals(
        grouped_signals,
        fft_rows=fft_rows,
        keep_values=keep_values,
    )
    return build_pseudo_spectrum_dataframe(
        fft_grouped,
        sample_order,
        sensor_order,
        fft_lengths,
    )


def preprocess_concatenate_only(df):
    grouped_signals, sample_order, sensor_order, sensor_lengths = extract_signals_from_first_row_labels(df)
    return build_pseudo_spectrum_dataframe(
        grouped_signals,
        sample_order,
        sensor_order,
        sensor_lengths,
    )


def add_cohort_to_preprocessed_dataset(df, separator="_", token_position=1):
    if "Sample" not in df.columns:
        raise ValueError("The processed dataset does not contain a 'Sample' column.")

    working_df = df.copy()
    working_df["Sample"] = working_df["Sample"].astype(str).str.strip()
    working_df.insert(
        1,
        "Cohort",
        working_df["Sample"].apply(
            lambda x: extract_cohort_from_name(
                x, separator=separator, token_position=token_position
            )
        ),
    )

    feature_df = working_df.drop(columns=["Sample", "Cohort"]).apply(
        pd.to_numeric, errors="coerce"
    )
    feature_df = feature_df.dropna(axis=1, how="all")

    if feature_df.empty:
        raise ValueError("No numeric features are available after preprocessing.")

    result = pd.concat(
        [
            working_df["Sample"].reset_index(drop=True),
            working_df["Cohort"].reset_index(drop=True),
            feature_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return result


def prepare_original_analysis_dataset(
    df,
    sample_col,
    cohort_mode="existing_cohort",
    cohort_col=None,
    separator="_",
    token_position=1,
):
    working_df = df.copy()
    working_df.columns = [str(col) for col in working_df.columns]

    if sample_col not in working_df.columns:
        raise ValueError("Please choose a valid sample column.")

    sample_series = working_df[sample_col].astype(str).str.strip()

    if cohort_mode == "existing_cohort":
        if cohort_col is None or cohort_col not in working_df.columns:
            raise ValueError("Please choose a valid cohort column.")
        if cohort_col == sample_col:
            raise ValueError("Sample column and cohort column must be different.")
        cohort_series = working_df[cohort_col].astype(str).str.strip()
        exclude_cols = [sample_col, cohort_col]
    else:
        cohort_series = sample_series.apply(
            lambda x: extract_cohort_from_name(
                x, separator=separator, token_position=token_position
            )
        )
        exclude_cols = [sample_col]

    feature_df = working_df.drop(columns=exclude_cols).apply(pd.to_numeric, errors="coerce")
    feature_df = feature_df.dropna(axis=1, how="all")

    if feature_df.empty:
        raise ValueError(
            "The original dataset does not contain numeric feature columns after excluding metadata columns."
        )

    result = pd.concat(
        [
            sample_series.rename("Sample").reset_index(drop=True),
            cohort_series.rename("Cohort").reset_index(drop=True),
            feature_df.reset_index(drop=True),
        ],
        axis=1,
    )

    blank_mask = result["Sample"].astype(str).str.strip().eq("")
    result = result.loc[~blank_mask].reset_index(drop=True)

    if result.empty:
        raise ValueError("No valid samples remain after preparing the original dataset.")

    return result


def get_feature_matrix_for_outlier_detection(df):
    feature_df = df.drop(columns=["Sample", "Cohort"], errors="ignore").apply(
        pd.to_numeric, errors="coerce"
    )
    feature_df = feature_df.dropna(axis=1, how="all")

    if feature_df.shape[1] < 2:
        raise ValueError(
            "At least 2 numeric feature columns are required for PCA outlier detection."
        )

    if len(feature_df) < 3:
        raise ValueError("At least 3 samples are required for PCA outlier detection.")

    X = np.array(feature_df, dtype=float, copy=True)

    all_nan_rows = np.all(np.isnan(X), axis=1)
    if np.any(all_nan_rows):
        keep_mask = ~all_nan_rows
        feature_df = feature_df.loc[keep_mask].reset_index(drop=True)
        reduced_df = df.loc[keep_mask].reset_index(drop=True)
        X = np.array(feature_df, dtype=float, copy=True)
    else:
        reduced_df = df.reset_index(drop=True)

    if np.isnan(X).all():
        raise ValueError("All feature values are missing after numeric conversion.")

    col_means = np.nanmean(X, axis=0)
    nan_positions = np.where(np.isnan(X))
    imputed_count = len(nan_positions[0])

    if imputed_count > 0:
        X = X.copy()
        X[nan_positions] = np.take(col_means, nan_positions[1])

    return reduced_df, feature_df.columns.tolist(), X, imputed_count


def compute_hotelling_outliers(scores, alpha=0.95):
    scores = np.asarray(scores, dtype=float)

    n_rows = scores.shape[0]
    if n_rows < 3:
        return np.zeros(n_rows, dtype=bool), np.full(n_rows, np.nan), None

    mean_scores = np.mean(scores, axis=0)

    cov_scores = np.atleast_2d(np.cov(scores, rowvar=False))
    inv_cov = np.linalg.pinv(cov_scores)
    chi2_cut = chi2.ppf(alpha, df=scores.shape[1])

    centered = scores - mean_scores
    distances_sq = np.einsum("ij,jk,ik->i", centered, inv_cov, centered)
    distances_sq = np.asarray(distances_sq, dtype=float)

    outliers = distances_sq > chi2_cut

    vals, vecs = np.linalg.eigh(cov_scores)
    vals = np.clip(vals, a_min=0, a_max=None)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    r = np.sqrt(chi2_cut)
    width = 2 * r * np.sqrt(vals[0]) if len(vals) > 0 else 0.0
    height = 2 * r * np.sqrt(vals[1]) if len(vals) > 1 else 0.0

    angle = 0.0
    if vecs.ndim == 2 and vecs.shape[0] >= 2 and vecs.shape[1] >= 1:
        angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))

    ellipse = {
        "center": mean_scores,
        "width": width,
        "height": height,
        "angle": angle,
    }

    return outliers, distances_sq, ellipse


def run_outlier_detection(df, mode="by_cohort", alpha=0.95):
    if "Sample" not in df.columns or "Cohort" not in df.columns:
        raise ValueError(
            "Dataset must contain 'Sample' and 'Cohort' columns before outlier detection."
        )

    reduced_df, feature_names, X, imputed_count = get_feature_matrix_for_outlier_detection(df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2)
    scores = pca.fit_transform(X_scaled)
    expl_var = pca.explained_variance_ratio_

    cohorts = reduced_df["Cohort"].astype(str).to_numpy()
    samples = reduced_df["Sample"].astype(str).to_numpy()

    outlier_mask = np.zeros(len(reduced_df), dtype=bool)
    distances_sq = np.full(len(reduced_df), np.nan)
    detection_group = np.array([""] * len(reduced_df), dtype=object)
    ellipse_specs = []
    notes = []

    if mode == "global":
        group_outliers, group_distances, ellipse = compute_hotelling_outliers(
            scores, alpha=alpha
        )
        outlier_mask[:] = group_outliers
        distances_sq[:] = group_distances
        detection_group[:] = "All samples"

        if ellipse is not None:
            ellipse_specs.append(
                {
                    "label": "All samples",
                    "edgecolor": "black",
                    "center": ellipse["center"],
                    "width": ellipse["width"],
                    "height": ellipse["height"],
                    "angle": ellipse["angle"],
                }
            )
    else:
        unique_cohorts = list(pd.unique(pd.Series(cohorts).astype(str)))
        color_lookup = make_cohort_color_lookup(unique_cohorts)

        for cohort in unique_cohorts:
            mask = cohorts == cohort
            cohort_scores = scores[mask]

            if cohort_scores.shape[0] < 3:
                notes.append(
                    f"Cohort '{cohort}' has fewer than 3 samples, so no cohort-specific outlier detection was applied."
                )
                detection_group[mask] = str(cohort)
                continue

            group_outliers, group_distances, ellipse = compute_hotelling_outliers(
                cohort_scores, alpha=alpha
            )

            outlier_mask[mask] = group_outliers
            distances_sq[mask] = group_distances
            detection_group[mask] = str(cohort)

            if ellipse is not None:
                ellipse_specs.append(
                    {
                        "label": str(cohort),
                        "edgecolor": color_lookup[str(cohort)],
                        "center": ellipse["center"],
                        "width": ellipse["width"],
                        "height": ellipse["height"],
                        "angle": ellipse["angle"],
                    }
                )

    score_df = pd.DataFrame(
        {
            "Index": np.arange(len(reduced_df)),
            "Sample": samples,
            "Cohort": cohorts,
            "PC1": scores[:, 0],
            "PC2": scores[:, 1],
            "DistanceSq": distances_sq,
            "Outlier": outlier_mask,
            "DetectionGroup": detection_group,
        }
    )

    return {
        "mode": mode,
        "alpha": alpha,
        "input_df": reduced_df,
        "feature_names": feature_names,
        "imputed_count": imputed_count,
        "scores_df": score_df,
        "outlier_mask": outlier_mask,
        "ellipse_specs": ellipse_specs,
        "expl_var": expl_var,
        "notes": notes,
    }


def get_analysis_matrix(df):
    if "Sample" not in df.columns or "Cohort" not in df.columns:
        raise ValueError("Dataset must contain 'Sample' and 'Cohort' columns.")

    feature_df = df.drop(columns=["Sample", "Cohort"], errors="ignore").apply(
        pd.to_numeric, errors="coerce"
    )
    feature_df = feature_df.dropna(axis=1, how="all")

    if feature_df.shape[1] < 3:
        raise ValueError("At least 3 numeric feature columns are required for 3D PCA/PLS-DA.")

    X = np.array(feature_df, dtype=float, copy=True)

    if np.isnan(X).all():
        raise ValueError("All feature values are missing after numeric conversion.")

    col_means = np.nanmean(X, axis=0)
    nan_positions = np.where(np.isnan(X))
    if len(nan_positions[0]) > 0:
        X = X.copy()
        X[nan_positions] = np.take(col_means, nan_positions[1])

    return feature_df.columns.tolist(), X


def run_pca_eda(df):
    feature_names, X = get_analysis_matrix(df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=3)
    scores = pca.fit_transform(X_scaled)
    expl_var = pca.explained_variance_ratio_

    result_df = pd.DataFrame(
        {
            "Sample": df["Sample"].astype(str).values,
            "Cohort": df["Cohort"].astype(str).values,
            "PC1": scores[:, 0],
            "PC2": scores[:, 1],
            "PC3": scores[:, 2],
        }
    )

    return {
        "table": result_df,
        "expl_var": expl_var,
        "feature_names": feature_names,
    }


def run_plsda_eda(df):
    feature_names, X = get_analysis_matrix(df)
    y = df["Cohort"].astype(str).values

    unique_classes = pd.unique(y)
    if len(unique_classes) < 2:
        raise ValueError("PLS-DA needs at least 2 cohorts.")
    if len(df) < 4:
        raise ValueError("PLS-DA needs at least 4 samples.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    y_dummies = pd.get_dummies(y)
    pls = PLSRegression(n_components=3)
    pls.fit(X_scaled, y_dummies)
    scores = pls.x_scores_

    if scores.shape[1] < 3:
        raise ValueError("PLS-DA could not produce 3 latent variables.")

    result_df = pd.DataFrame(
        {
            "Sample": df["Sample"].astype(str).values,
            "Cohort": df["Cohort"].astype(str).values,
            "LV1": scores[:, 0],
            "LV2": scores[:, 1],
            "LV3": scores[:, 2],
        }
    )

    return {
        "table": result_df,
        "feature_names": feature_names,
    }


def parse_hidden_layers(hidden_text):
    cleaned = str(hidden_text).strip()
    if cleaned == "":
        return (100,)
    parts = [p.strip() for p in cleaned.split(",") if p.strip() != ""]
    values = tuple(int(p) for p in parts)
    if len(values) == 0:
        return (100,)
    return values


def make_models_from_inputs(input):
    models = {}

    selected = input.classifier_models()
    if not selected:
        return models

    selected_set = set(selected)

    if "logistic_regression" in selected_set:
        models["Logistic Regression"] = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=float(input.logreg_c()),
                        max_iter=int(input.logreg_max_iter()),
                        solver="lbfgs",
                    ),
                ),
            ]
        )

    if "svm" in selected_set:
        models["SVM"] = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        C=float(input.svm_c()),
                        kernel=input.svm_kernel(),
                        gamma=input.svm_gamma(),
                        probability=True,
                    ),
                ),
            ]
        )

    if "decision_tree" in selected_set:
        raw_max_depth = input.dt_max_depth()
        max_depth = int(raw_max_depth) if raw_max_depth is not None else None
        if max_depth is not None and max_depth < 1:
            max_depth = None

        models["Decision Tree"] = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=int(input.dt_min_samples_split()),
            random_state=int(input.random_state()),
        )

    if "random_forest" in selected_set:
        raw_max_depth = input.rf_max_depth()
        max_depth = int(raw_max_depth) if raw_max_depth is not None else None
        if max_depth is not None and max_depth < 1:
            max_depth = None

        models["Random Forest"] = RandomForestClassifier(
            n_estimators=int(input.rf_n_estimators()),
            max_depth=max_depth,
            random_state=int(input.random_state()),
            n_jobs=-1,
        )

    if "gradient_boosting" in selected_set:
        models["Gradient Boosting"] = GradientBoostingClassifier(
            n_estimators=int(input.gb_n_estimators()),
            learning_rate=float(input.gb_learning_rate()),
            max_depth=int(input.gb_max_depth()),
            random_state=int(input.random_state()),
        )

    if "ann" in selected_set:
        models["ANN"] = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=parse_hidden_layers(input.ann_hidden_layers()),
                        activation=input.ann_activation(),
                        alpha=float(input.ann_alpha()),
                        max_iter=int(input.ann_max_iter()),
                        random_state=int(input.random_state()),
                    ),
                ),
            ]
        )

    return models


def run_classification_suite(df, input):
    if "Sample" not in df.columns or "Cohort" not in df.columns:
        raise ValueError("Dataset must contain 'Sample' and 'Cohort' columns.")

    feature_names, X = get_analysis_matrix(df)
    y = df["Cohort"].astype(str).values

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError("Classification needs at least 2 cohorts.")
    if len(df) < 6:
        raise ValueError("Classification needs at least 6 samples.")

    selected_models = make_models_from_inputs(input)
    if not selected_models:
        raise ValueError("Please select at least one classification model.")

    test_size = float(input.test_size())
    random_state = int(input.random_state())
    cv_folds = int(input.cv_folds())

    min_class_count = pd.Series(y).value_counts().min()
    if min_class_count < 2:
        raise ValueError(
            "Each cohort needs at least 2 samples for a stratified train/test split."
        )

    if cv_folds > min_class_count:
        raise ValueError(
            f"CV folds ({cv_folds}) cannot be greater than the smallest cohort size ({min_class_count})."
        )

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        np.arange(len(y)),
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    summary_rows = []
    confusion_data = {}
    roc_data = {}

    class_order = np.unique(y)

    for model_name, model in selected_models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=1)
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

        auc_value = np.nan
        score_values = None

        try:
            if hasattr(model, "predict_proba"):
                score_values = model.predict_proba(X_test)
            elif hasattr(model, "decision_function"):
                score_values = model.decision_function(X_test)

            if score_values is not None:
                y_test_binarized = label_binarize(y_test, classes=class_order)

                if len(class_order) == 2:
                    if np.ndim(score_values) == 2 and score_values.shape[1] > 1:
                        auc_value = roc_auc_score(np.ravel(y_test_binarized), np.ravel(score_values[:, 1]))
                    else:
                        auc_value = roc_auc_score(np.ravel(y_test_binarized), np.ravel(score_values))
                else:
                    auc_value = roc_auc_score(
                        y_test_binarized,
                        score_values,
                        multi_class="ovr",
                        average="weighted",
                    )
        except Exception:
            auc_value = np.nan

        summary_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy,
                "Precision_weighted": precision,
                "Recall_weighted": recall,
                "F1_weighted": f1,
                "CV_Accuracy_Mean": cv_mean,
                "CV_Accuracy_SD": cv_std,
                "ROC_AUC": auc_value,
            }
        )

        cm = confusion_matrix(y_test, y_pred, labels=class_order)
        confusion_data[model_name] = {
            "matrix": cm,
            "labels": class_order,
            "y_test": y_test,
            "y_pred": y_pred,
        }

        roc_data[model_name] = {
            "score_values": score_values,
            "y_test": y_test,
            "class_order": class_order,
        }

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["Accuracy", "CV_Accuracy_Mean"], ascending=False
    ).reset_index(drop=True)

    best_model_name = summary_df.iloc[0]["Model"]

    return {
        "summary_df": summary_df,
        "confusion_data": confusion_data,
        "roc_data": roc_data,
        "best_model_name": best_model_name,
        "feature_names": feature_names,
        "train_size": len(X_train),
        "test_size_count": len(X_test),
        "n_classes": len(unique_classes),
        "classes": class_order,
    }


def finalize_2d_figure(fig):
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.22, top=0.92)
    return fig


def finalize_3d_figure(fig):
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.12, top=0.92)
    return fig


# =========================================================
# UI
# =========================================================
app_ui = ui.page_fluid(
    ui.tags.head(
        ui.tags.style(
            """
            body {
                background: linear-gradient(135deg, #f8fbff 0%, #eef4ff 100%);
                font-family: Arial, Helvetica, sans-serif;
            }

            .main-title {
                font-size: 2.35rem;
                font-weight: 700;
                color: #1f2d3d;
                text-align: center;
                margin-top: 25px;
                margin-bottom: 10px;
            }

            .subtitle {
                font-size: 1.10rem;
                text-align: center;
                color: #4a5a6a;
                margin-bottom: 30px;
            }

            .app-card {
                max-width: 1180px;
                margin: 0 auto;
                background: white;
                padding: 35px;
                border-radius: 20px;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
            }

            .section-label {
                font-size: 1.40rem;
                font-weight: 600;
                color: #243447;
                margin-bottom: 15px;
                margin-top: 10px;
            }

            .btn-primary {
                font-size: 1.02rem;
                font-weight: 600;
                padding: 12px 28px;
                border-radius: 12px;
            }

            .selected-box {
                margin-top: 18px;
                font-size: 1rem;
                background: #f3f7fb;
                border-left: 6px solid #0d6efd;
                padding: 16px;
                border-radius: 10px;
                color: #22313f;
                white-space: pre-wrap;
            }

            .info-box {
                margin-top: 14px;
                margin-bottom: 14px;
                font-size: 0.98rem;
                background: #fff8e8;
                border-left: 6px solid #f0ad4e;
                padding: 14px;
                border-radius: 10px;
                color: #5c4813;
                white-space: pre-wrap;
            }

            .success-box {
                margin-top: 16px;
                margin-bottom: 16px;
                font-size: 1rem;
                background: #eefaf1;
                border-left: 6px solid #28a745;
                padding: 14px;
                border-radius: 10px;
                color: #1f5130;
            }

            .action-row {
                display: flex;
                gap: 12px;
                flex-wrap: wrap;
                margin-top: 18px;
                margin-bottom: 10px;
            }

            .step-note {
                font-size: 1rem;
                color: #5a6672;
                margin-bottom: 18px;
            }

            .shiny-input-radiogroup label {
                white-space: nowrap;
            }
            """
        )
    ),
    ui.div(
        ui.h1(
            "E-Tongue Analysis Studio for Breast Cancer Diagnosis",
            class_="main-title",
        ),
        ui.p(
            "Interactive workflow for preprocessing, outlier handling, EDA, and classification of voltammetric e-tongue data.",
            class_="subtitle",
        ),
        ui.div(
            ui.div(
                ui.input_text("step_state", None, value="sample_type"),
                ui.input_text("path_state", None, value=""),
                ui.input_text("real_mode_state", None, value=""),
                style="display:none;",
            ),

            ui.panel_conditional(
                "input.step_state === 'sample_type'",
                ui.div(
                    ui.div("Step 1: Select the sample type", class_="section-label"),
                    ui.p(
                        "Choose whether you want to work with artificial urine samples or real urine samples.",
                        class_="step-note",
                    ),
                    ui.input_radio_buttons(
                        "sample_type",
                        None,
                        choices={
                            "artificial_urine": "Artificial urine samples",
                            "real_urine": "Real urine samples",
                        },
                        selected="artificial_urine",
                    ),
                    ui.div(
                        ui.input_action_button("next_sample_type", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'workflow_choice'",
                ui.div(
                    ui.div("Step 2: Select the workflow", class_="section-label"),
                    ui.p(
                        "Artificial urine was selected. Choose whether you want to generate compositions or work with a dataset.",
                        class_="step-note",
                    ),
                    ui.input_radio_buttons(
                        "workflow_choice",
                        None,
                        choices={
                            "random_generator": "Random sample generator",
                            "data_analysis": "Preprocessing / data analysis",
                        },
                        selected="data_analysis",
                    ),
                    ui.div(
                        ui.input_action_button("back_from_workflow", "Back"),
                        ui.input_action_button("next_workflow", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'real_urine_choice'",
                ui.div(
                    ui.div("Step 2: Choose the real urine workflow", class_="section-label"),
                    ui.p(
                        "Choose whether you want preprocessing or direct data analysis of the original real urine dataset.",
                        class_="step-note",
                    ),
                    ui.input_radio_buttons(
                        "real_urine_mode",
                        None,
                        choices={
                            "preprocessing": "Preprocessing",
                            "original_analysis": "Data analysis of original data",
                        },
                        selected="preprocessing",
                    ),
                    ui.div(
                        ui.input_action_button("back_from_real_choice", "Back"),
                        ui.input_action_button("next_real_choice", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'generator'",
                ui.div(
                    ui.div(
                        "Step 3: Configure and generate artificial urine composition",
                        class_="section-label",
                    ),
                    ui.h5("Homovanillate range"),
                    ui.row(
                        ui.column(6, ui.input_numeric("hva_min", "Minimum", value=1.15, step=0.01)),
                        ui.column(6, ui.input_numeric("hva_max", "Maximum", value=1.44, step=0.01)),
                    ),
                    ui.h5("5-Hydroxyindoleacetate range"),
                    ui.row(
                        ui.column(6, ui.input_numeric("hiaa_min", "Minimum", value=1.00, step=0.01)),
                        ui.column(6, ui.input_numeric("hiaa_max", "Maximum", value=1.30, step=0.01)),
                    ),
                    ui.h5("2,5-Dihydroxybenzoate range"),
                    ui.row(
                        ui.column(6, ui.input_numeric("dhb_min", "Minimum", value=1.10, step=0.01)),
                        ui.column(6, ui.input_numeric("dhb_max", "Maximum", value=4.20, step=0.01)),
                    ),
                    ui.h5("Creatinine range"),
                    ui.row(
                        ui.column(6, ui.input_numeric("creat_min", "Minimum", value=1.65, step=0.01)),
                        ui.column(6, ui.input_numeric("creat_max", "Maximum", value=5.75, step=0.01)),
                    ),
                    ui.h5("Other settings"),
                    ui.row(
                        ui.column(
                            6,
                            ui.input_numeric(
                                "init_creat",
                                "Initial creatinine concentration",
                                value=1.65,
                                step=0.01,
                            ),
                        ),
                        ui.column(
                            6,
                            ui.input_numeric(
                                "n_samples",
                                "Number of samples",
                                value=15,
                                min=1,
                                step=1,
                            ),
                        ),
                    ),
                    ui.div(
                        "Initial creatinine concentration is used as a reference to scale biomarker concentrations in the simulated samples.",
                        class_="info-box",
                    ),
                    ui.div(
                        ui.output_text_verbatim("generation_error"),
                        class_="selected-box",
                    ),
                    ui.div(
                        ui.input_action_button("back_from_generator", "Back"),
                        ui.input_action_button("generate_btn", "Generate composition", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'generator_results'",
                ui.div(
                    ui.div("Step 4: Review and save generated composition", class_="section-label"),
                    ui.div("Composition generated successfully.", class_="success-box"),
                    ui.output_data_frame("artificial_urine_table"),
                    ui.div(
                        ui.input_action_button("back_from_generator_results", "Back"),
                        ui.download_button(
                            "download_samples",
                            "Save composition as Excel",
                            class_="btn-primary",
                        ),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'analysis_path_artificial'",
                ui.div(
                    ui.div("Step 3: Choose the dataset path", class_="section-label"),
                    ui.p(
                        "Choose how the dataset should be handled before outlier detection and later analysis.",
                        class_="step-note",
                    ),
                    ui.input_radio_buttons(
                        "analysis_path_artificial",
                        None,
                        choices={
                            "fft_concat": "FFT + concatenate by sample",
                            "concat_only": "Concatenate by sample",
                            "original": "Original dataset",
                        },
                        selected="fft_concat",
                    ),
                    ui.div(
                        ui.input_action_button("back_from_analysis_path_artificial", "Back"),
                        ui.input_action_button("next_analysis_path_artificial", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'analysis_path_real'",
                ui.div(
                    ui.div("Step 3: Choose the preprocessing path", class_="section-label"),
                    ui.p(
                        "Choose the preprocessing method for the real urine dataset.",
                        class_="step-note",
                    ),
                    ui.input_radio_buttons(
                        "analysis_path_real",
                        None,
                        choices={
                            "fft_concat": "FFT + concatenate by sample",
                            "concat_only": "Concatenate by sample",
                        },
                        selected="fft_concat",
                    ),
                    ui.div(
                        ui.input_action_button("back_from_analysis_path_real", "Back"),
                        ui.input_action_button("next_analysis_path_real", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'upload_analysis'",
                ui.div(
                    ui.div("Step 4: Upload dataset and prepare metadata", class_="section-label"),

                    ui.panel_conditional(
                        "input.path_state === 'fft_concat' || input.path_state === 'concat_only'",
                        ui.div(
                            ui.div(
                                "Expected file structure:\n"
                                "- each column = one DPV signal\n"
                                "- first row = sensor-sample label\n"
                                "- remaining rows = numeric DPV values\n"
                                "- columns with the same sample name are grouped automatically\n\n"
                                "Recommended label format:\n"
                                "Sensor1-Cancer_P01\n"
                                "Sensor2-Cancer_P01\n"
                                "Sensor1-Control_P02\n\n"
                                "In this example, the cohort separator inside the sample name is '_' and the cohort token position is 1.",
                                class_="info-box",
                            ),
                            ui.p(
                                "Upload the dataset. Then define how cohort names should be extracted from the sample names.",
                                class_="step-note",
                            ),
                            ui.panel_conditional(
                                "input.path_state === 'fft_concat'",
                                ui.row(
                                    ui.column(
                                        6,
                                        ui.input_numeric(
                                            "fft_rows",
                                            "FFT row count",
                                            value=287,
                                            min=1,
                                            step=1,
                                        ),
                                    ),
                                    ui.column(
                                        6,
                                        ui.input_numeric(
                                            "fft_keep_values",
                                            "Number of Fourier values to keep",
                                            value=25,
                                            min=1,
                                            step=1,
                                        ),
                                    ),
                                ),
                            ),
                            ui.row(
                                ui.column(
                                    6,
                                    ui.input_text(
                                        "sample_name_separator_preprocessed",
                                        "Separator inside the sample name",
                                        value="_",
                                    ),
                                ),
                                ui.column(
                                    6,
                                    ui.input_numeric(
                                        "cohort_token_position_preprocessed",
                                        "Cohort token position in sample name",
                                        value=1,
                                        min=1,
                                        step=1,
                                    ),
                                ),
                            ),
                        ),
                    ),

                    ui.panel_conditional(
                        "input.path_state === 'original'",
                        ui.div(
                            ui.p(
                                "Upload the original dataset, then define where sample and cohort information come from.",
                                class_="step-note",
                            ),
                            ui.input_selectize(
                                "original_sample_col",
                                "Sample column",
                                choices={},
                                selected=None,
                            ),
                            ui.input_radio_buttons(
                                "original_cohort_mode",
                                "Cohort definition",
                                choices={
                                    "existing_cohort": "Use an existing cohort column",
                                    "parse_sample": "Parse cohort from the sample names",
                                },
                                selected="existing_cohort",
                            ),
                            ui.panel_conditional(
                                "input.original_cohort_mode === 'existing_cohort'",
                                ui.input_selectize(
                                    "original_cohort_col",
                                    "Cohort column",
                                    choices={},
                                    selected=None,
                                ),
                            ),
                            ui.panel_conditional(
                                "input.original_cohort_mode === 'parse_sample'",
                                ui.row(
                                    ui.column(
                                        6,
                                        ui.input_text(
                                            "sample_name_separator_original",
                                            "Separator inside the sample name",
                                            value="_",
                                        ),
                                    ),
                                    ui.column(
                                        6,
                                        ui.input_numeric(
                                            "cohort_token_position_original",
                                            "Cohort token position in sample name",
                                            value=1,
                                            min=1,
                                            step=1,
                                        ),
                                    ),
                                ),
                            ),
                            ui.div(
                                "This supports more than two cohorts. For example:\n"
                                "Cancer_P01, Control_P02, Benign_P03, Stage2_P04",
                                class_="info-box",
                            ),
                        ),
                    ),

                    ui.input_file(
                        "analysis_file",
                        "Browse dataset",
                        accept=[".csv", ".xlsx", ".xls"],
                    ),

                    ui.div(
                        ui.output_text_verbatim("analysis_error_text"),
                        class_="selected-box",
                    ),

                    ui.div(
                        ui.input_action_button("back_from_upload", "Back"),
                        ui.input_action_button("next_upload_analysis", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'outlier_step'",
                ui.div(
                    ui.div("Step 5: Outlier handling", class_="section-label"),
                    ui.div(
                        "Recommended option: detect outliers within each cohort separately. "
                        "This is usually better than one global detection because true cohort differences are less likely to be flagged as outliers.",
                        class_="info-box",
                    ),
                    ui.div(
                        ui.output_text_verbatim("prepared_status_text"),
                        class_="selected-box",
                    ),
                    ui.input_radio_buttons(
                        "outlier_mode",
                        "Outlier detection mode",
                        choices={
                            "skip": "Skip outlier detection for now",
                            "by_cohort": "Detect outliers within each cohort separately (recommended)",
                            "global": "Detect outliers across all samples together",
                        },
                        selected="by_cohort",
                    ),
                    ui.panel_conditional(
                        "input.outlier_mode !== 'skip'",
                        ui.div(
                            ui.input_action_button("run_outlier_detection", "Run outlier detection", class_="btn-primary"),
                            ui.input_checkbox(
                                "remove_detected_outliers",
                                "Remove detected outliers before continuing",
                                value=False,
                            ),
                        ),
                    ),
                    ui.div(
                        ui.output_text_verbatim("outlier_status_text"),
                        class_="selected-box",
                    ),
                    ui.output_plot("outlier_plot"),
                    ui.output_data_frame("outlier_table"),
                    ui.div(
                        ui.input_action_button("back_from_outlier", "Back"),
                        ui.input_action_button("next_from_outlier", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'eda_step'",
                ui.div(
                    ui.div("Step 6: EDA using PCA and PLS-DA", class_="section-label"),
                    ui.div(
                        "This step uses the dataset after outlier handling. PCA is unsupervised. PLS-DA is supervised and uses the cohort labels.",
                        class_="info-box",
                    ),
                    ui.div(
                        ui.output_text_verbatim("eda_status_text"),
                        class_="selected-box",
                    ),

                    ui.h4("3D PCA score plot"),
                    ui.output_plot("eda_pca_plot"),
                    ui.output_data_frame("eda_pca_table"),

                    ui.h4("3D PLS-DA score plot"),
                    ui.output_plot("eda_plsda_plot"),
                    ui.output_data_frame("eda_plsda_table"),

                    ui.div(
                        ui.input_action_button("back_from_eda", "Back"),
                        ui.input_action_button("next_from_eda", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'classification_step'",
                ui.div(
                    ui.div("Step 7: Multivariate classification", class_="section-label"),
                    ui.div(
                        "Choose one or more classification models, set the main parameters, then run the analysis. "
                        "The app will report performance for each selected model and show comparison plots.",
                        class_="info-box",
                    ),
                    ui.input_checkbox_group(
                        "classifier_models",
                        "Classification methods",
                        choices={
                            "logistic_regression": "Logistic Regression",
                            "svm": "SVM",
                            "decision_tree": "Decision Tree",
                            "random_forest": "Random Forest",
                            "gradient_boosting": "Gradient Boosting",
                            "ann": "ANN (MLP)",
                        },
                        selected=[
                            "logistic_regression",
                            "svm",
                            "random_forest",
                            "gradient_boosting",
                        ],
                    ),
                    ui.row(
                        ui.column(
                            4,
                            ui.input_numeric(
                                "test_size",
                                "Test set proportion",
                                value=0.30,
                                min=0.10,
                                max=0.50,
                                step=0.05,
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_numeric(
                                "cv_folds",
                                "Cross-validation folds",
                                value=3,
                                min=2,
                                step=1,
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_numeric(
                                "random_state",
                                "Random state",
                                value=42,
                                min=1,
                                step=1,
                            ),
                        ),
                    ),

                    ui.h4("Logistic Regression"),
                    ui.row(
                        ui.column(
                            6,
                            ui.input_numeric(
                                "logreg_c",
                                "Regularization strength inverse (C)",
                                value=1.0,
                                min=0.001,
                                step=0.1,
                            ),
                        ),
                        ui.column(
                            6,
                            ui.input_numeric(
                                "logreg_max_iter",
                                "Max iterations",
                                value=1000,
                                min=100,
                                step=100,
                            ),
                        ),
                    ),

                    ui.h4("SVM"),
                    ui.row(
                        ui.column(
                            4,
                            ui.input_numeric(
                                "svm_c",
                                "C",
                                value=1.0,
                                min=0.001,
                                step=0.1,
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_selectize(
                                "svm_kernel",
                                "Kernel",
                                choices=["linear", "rbf", "poly", "sigmoid"],
                                selected="rbf",
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_selectize(
                                "svm_gamma",
                                "Gamma",
                                choices=["scale", "auto"],
                                selected="scale",
                            ),
                        ),
                    ),

                    ui.h4("Decision Tree"),
                    ui.row(
                        ui.column(
                            6,
                            ui.input_numeric(
                                "dt_max_depth",
                                "Max depth (0 or blank means unlimited)",
                                value=5,
                                min=0,
                                step=1,
                            ),
                        ),
                        ui.column(
                            6,
                            ui.input_numeric(
                                "dt_min_samples_split",
                                "Min samples split",
                                value=2,
                                min=2,
                                step=1,
                            ),
                        ),
                    ),

                    ui.h4("Random Forest"),
                    ui.row(
                        ui.column(
                            4,
                            ui.input_numeric(
                                "rf_n_estimators",
                                "Number of trees",
                                value=120,
                                min=10,
                                step=10,
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_numeric(
                                "rf_max_depth",
                                "Max depth (0 or blank means unlimited)",
                                value=10,
                                min=0,
                                step=1,
                            ),
                        ),
                        ui.column(
                            4,
                            ui.div(
                                "Uses the same random state as above.",
                                class_="step-note",
                            ),
                        ),
                    ),

                    ui.h4("Gradient Boosting"),
                    ui.row(
                        ui.column(
                            4,
                            ui.input_numeric(
                                "gb_n_estimators",
                                "Number of estimators",
                                value=80,
                                min=10,
                                step=10,
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_numeric(
                                "gb_learning_rate",
                                "Learning rate",
                                value=0.05,
                                min=0.001,
                                step=0.01,
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_numeric(
                                "gb_max_depth",
                                "Max depth",
                                value=3,
                                min=1,
                                step=1,
                            ),
                        ),
                    ),

                    ui.h4("ANN (MLP)"),
                    ui.row(
                        ui.column(
                            4,
                            ui.input_text(
                                "ann_hidden_layers",
                                "Hidden layers (comma-separated)",
                                value="100,50",
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_selectize(
                                "ann_activation",
                                "Activation",
                                choices=["relu", "tanh", "logistic"],
                                selected="relu",
                            ),
                        ),
                        ui.column(
                            4,
                            ui.input_numeric(
                                "ann_alpha",
                                "L2 regularization (alpha)",
                                value=0.0001,
                                min=0.00001,
                                step=0.0001,
                            ),
                        ),
                    ),
                    ui.row(
                        ui.column(
                            4,
                            ui.input_numeric(
                                "ann_max_iter",
                                "Max iterations",
                                value=600,
                                min=200,
                                step=100,
                            ),
                        ),
                    ),

                    ui.div(
                        ui.input_action_button("run_classification", "Run classification", class_="btn-primary"),
                        class_="action-row",
                    ),

                    ui.div(
                        ui.output_text_verbatim("classification_status_text"),
                        class_="selected-box",
                    ),

                    ui.h4("Model performance summary"),
                    ui.output_data_frame("classification_summary_table"),
                    ui.output_plot("classification_comparison_plot"),

                    ui.h4("Selected model confusion matrix"),
                    ui.output_ui("selected_model_ui"),
                    ui.output_plot("classification_confusion_plot"),

                    ui.h4("Selected model ROC / probability plot"),
                    ui.output_plot("classification_roc_plot"),

                    ui.div(
                        ui.input_action_button("back_from_classification", "Back"),
                        ui.input_action_button("next_from_classification", "Next", class_="btn-primary"),
                        class_="action-row",
                    ),
                ),
            ),

            ui.panel_conditional(
                "input.step_state === 'analysis_results'",
                ui.div(
                    ui.div("Step 8: Review final dataset", class_="section-label"),
                    ui.div("Dataset and model evaluation are ready.", class_="success-box"),
                    ui.div(
                        ui.output_text_verbatim("final_status_text"),
                        class_="selected-box",
                    ),
                    ui.output_data_frame("analysis_preview"),
                    ui.div(
                        ui.input_action_button("back_from_analysis_results", "Back"),
                        ui.download_button(
                            "download_processed_analysis",
                            "Download final dataset",
                            class_="btn-primary",
                        ),
                        class_="action-row",
                    ),
                ),
            ),
            class_="app-card",
        ),
    ),
)


# =========================================================
# Server
# =========================================================
def server(input, output, session):
    prepared_df_value = reactive.value(None)
    final_df_value = reactive.value(None)
    prepared_status_value = reactive.value("")
    final_status_value = reactive.value("")
    analysis_error_value = reactive.value("")
    outlier_status_value = reactive.value("")
    outlier_results_value = reactive.value(None)
    eda_status_value = reactive.value("")
    classification_status_value = reactive.value("")
    classification_results_value = reactive.value(None)
    pca_results_value = reactive.value(None)
    plsda_results_value = reactive.value(None)

    def go_to_step(step_name):
        ui.update_text("step_state", value=step_name)

    def set_path(path_name):
        ui.update_text("path_state", value=path_name if path_name else "")

    def set_real_mode(mode_name):
        ui.update_text("real_mode_state", value=mode_name if mode_name else "")

    def clear_analysis_state():
        prepared_df_value.set(None)
        final_df_value.set(None)
        prepared_status_value.set("")
        final_status_value.set("")
        analysis_error_value.set("")
        outlier_status_value.set("")
        outlier_results_value.set(None)
        eda_status_value.set("")
        classification_status_value.set("")
        classification_results_value.set(None)
        pca_results_value.set(None)
        plsda_results_value.set(None)

    def safe_input_value(name, default=None):
        try:
            return getattr(input, name)()
        except Exception:
            return default

    @reactive.effect
    @reactive.event(input.analysis_file)
    def _update_original_column_choices():
        try:
            if safe_input_value("path_state") != "original":
                return

            fileinfo = input.analysis_file()
            if not fileinfo:
                return

            df = read_uploaded_dataset(fileinfo, header="infer")
            if df is None:
                return

            df.columns = [str(col) for col in df.columns]
            columns = list(df.columns)
            choices = {col: col for col in columns}

            sample_default = choose_default_column(columns, ["Sample", "SampleID", "Sample_ID"], 0)
            cohort_default = choose_default_column(columns, ["Cohort", "Class", "Group", "Label"], 1)

            ui.update_selectize("original_sample_col", choices=choices, selected=sample_default)
            ui.update_selectize("original_cohort_col", choices=choices, selected=cohort_default)
        except Exception:
            pass

    @reactive.effect
    @reactive.event(input.next_sample_type)
    def _next_from_sample_type():
        sample_type = safe_input_value("sample_type")
        set_path("")
        set_real_mode("")
        clear_analysis_state()

        if sample_type == "artificial_urine":
            go_to_step("workflow_choice")
        elif sample_type == "real_urine":
            go_to_step("real_urine_choice")

    @reactive.effect
    @reactive.event(input.back_from_workflow)
    def _back_from_workflow():
        go_to_step("sample_type")

    @reactive.effect
    @reactive.event(input.next_workflow)
    def _next_from_workflow():
        workflow_choice = safe_input_value("workflow_choice")
        set_path("")

        if workflow_choice == "random_generator":
            go_to_step("generator")
        elif workflow_choice == "data_analysis":
            go_to_step("analysis_path_artificial")

    @reactive.effect
    @reactive.event(input.back_from_real_choice)
    def _back_from_real_choice():
        go_to_step("sample_type")

    @reactive.effect
    @reactive.event(input.next_real_choice)
    def _next_from_real_choice():
        real_mode = safe_input_value("real_urine_mode")
        set_real_mode(real_mode)

        if real_mode == "preprocessing":
            set_path("")
            go_to_step("analysis_path_real")
        elif real_mode == "original_analysis":
            set_path("original")
            go_to_step("upload_analysis")

    @reactive.effect
    @reactive.event(input.back_from_generator)
    def _back_from_generator():
        go_to_step("workflow_choice")

    @reactive.effect
    @reactive.event(input.generate_btn)
    def _go_to_generator_results():
        try:
            generated_df()
            go_to_step("generator_results")
        except Exception:
            pass

    @reactive.effect
    @reactive.event(input.back_from_generator_results)
    def _back_from_generator_results():
        go_to_step("generator")

    @reactive.effect
    @reactive.event(input.back_from_analysis_path_artificial)
    def _back_from_analysis_path_artificial():
        go_to_step("workflow_choice")

    @reactive.effect
    @reactive.event(input.next_analysis_path_artificial)
    def _next_from_analysis_path_artificial():
        selected_path = safe_input_value("analysis_path_artificial")

        if selected_path:
            clear_analysis_state()
            set_path(selected_path)
            go_to_step("upload_analysis")

    @reactive.effect
    @reactive.event(input.back_from_analysis_path_real)
    def _back_from_analysis_path_real():
        go_to_step("real_urine_choice")

    @reactive.effect
    @reactive.event(input.next_analysis_path_real)
    def _next_from_analysis_path_real():
        selected_path = safe_input_value("analysis_path_real")

        if selected_path:
            clear_analysis_state()
            set_path(selected_path)
            go_to_step("upload_analysis")

    @reactive.effect
    @reactive.event(input.back_from_upload)
    def _back_from_upload():
        clear_analysis_state()

        sample_type = safe_input_value("sample_type")
        real_mode = safe_input_value("real_mode_state")
        path = safe_input_value("path_state")

        if sample_type == "artificial_urine":
            go_to_step("analysis_path_artificial")
        elif sample_type == "real_urine":
            if real_mode == "original_analysis" and path == "original":
                go_to_step("real_urine_choice")
            else:
                go_to_step("analysis_path_real")

    @reactive.effect
    @reactive.event(input.back_from_outlier)
    def _back_from_outlier():
        go_to_step("upload_analysis")

    @reactive.effect
    @reactive.event(input.back_from_eda)
    def _back_from_eda():
        go_to_step("outlier_step")

    @reactive.effect
    @reactive.event(input.back_from_classification)
    def _back_from_classification():
        go_to_step("eda_step")

    @reactive.effect
    @reactive.event(input.back_from_analysis_results)
    def _back_from_analysis_results():
        go_to_step("classification_step")

    @reactive.calc
    def generated_df():
        homovanillate_range = (float(input.hva_min()), float(input.hva_max()))
        hydroxyindoleacetate_range = (float(input.hiaa_min()), float(input.hiaa_max()))
        dihydroxybenzoate_range = (float(input.dhb_min()), float(input.dhb_max()))
        creatinine_range = (float(input.creat_min()), float(input.creat_max()))
        initial_creatinine_concentration = float(input.init_creat())
        n_samples = int(input.n_samples())

        if homovanillate_range[0] >= homovanillate_range[1]:
            raise ValueError("Homovanillate minimum must be smaller than maximum.")
        if hydroxyindoleacetate_range[0] >= hydroxyindoleacetate_range[1]:
            raise ValueError("5-Hydroxyindoleacetate minimum must be smaller than maximum.")
        if dihydroxybenzoate_range[0] >= dihydroxybenzoate_range[1]:
            raise ValueError("2,5-Dihydroxybenzoate minimum must be smaller than maximum.")
        if creatinine_range[0] >= creatinine_range[1]:
            raise ValueError("Creatinine minimum must be smaller than maximum.")
        if initial_creatinine_concentration <= 0:
            raise ValueError("Initial creatinine concentration must be greater than 0.")
        if n_samples < 1:
            raise ValueError("Number of samples must be at least 1.")

        return generate_artificial_urine(
            homovanillate_range=homovanillate_range,
            hydroxyindoleacetate_range=hydroxyindoleacetate_range,
            dihydroxybenzoate_range=dihydroxybenzoate_range,
            creatinine_range=creatinine_range,
            initial_creatinine_concentration=initial_creatinine_concentration,
            n_samples=n_samples,
        )

    @reactive.effect
    @reactive.event(input.next_upload_analysis)
    def _prepare_uploaded_dataset():
        analysis_error_value.set("Preparing dataset, please wait...")
        outlier_status_value.set("")
        outlier_results_value.set(None)
        final_df_value.set(None)
        final_status_value.set("")
        eda_status_value.set("")
        classification_status_value.set("")
        classification_results_value.set(None)
        pca_results_value.set(None)
        plsda_results_value.set(None)

        try:
            fileinfo = input.analysis_file()
            if not fileinfo:
                raise ValueError("Please browse and upload a dataset first.")

            path = safe_input_value("path_state")
            if not path:
                raise ValueError("Please choose a dataset path first.")

            if path == "original":
                raw_df = read_uploaded_dataset(fileinfo, header="infer")
                sample_col = safe_input_value("original_sample_col")
                cohort_mode = safe_input_value("original_cohort_mode", "existing_cohort")

                if cohort_mode == "existing_cohort":
                    cohort_col = safe_input_value("original_cohort_col")
                    prepared_df = prepare_original_analysis_dataset(
                        raw_df,
                        sample_col=sample_col,
                        cohort_mode="existing_cohort",
                        cohort_col=cohort_col,
                    )
                else:
                    prepared_df = prepare_original_analysis_dataset(
                        raw_df,
                        sample_col=sample_col,
                        cohort_mode="parse_sample",
                        separator=safe_input_value("sample_name_separator_original", "_"),
                        token_position=int(safe_input_value("cohort_token_position_original", 1)),
                    )

            elif path == "fft_concat":
                raw_df = read_uploaded_dataset(fileinfo, header=None)
                processed_df = preprocess_fft_and_concatenate(
                    raw_df,
                    fft_rows=int(input.fft_rows()),
                    keep_values=int(input.fft_keep_values()),
                )
                prepared_df = add_cohort_to_preprocessed_dataset(
                    processed_df,
                    separator=safe_input_value("sample_name_separator_preprocessed", "_"),
                    token_position=int(safe_input_value("cohort_token_position_preprocessed", 1)),
                )

            elif path == "concat_only":
                raw_df = read_uploaded_dataset(fileinfo, header=None)
                processed_df = preprocess_concatenate_only(raw_df)
                prepared_df = add_cohort_to_preprocessed_dataset(
                    processed_df,
                    separator=safe_input_value("sample_name_separator_preprocessed", "_"),
                    token_position=int(safe_input_value("cohort_token_position_preprocessed", 1)),
                )
            else:
                raise ValueError("Invalid dataset path selected.")

            cohorts = prepared_df["Cohort"].astype(str)
            cohort_counts = cohorts.value_counts().to_dict()
            cohort_text = ", ".join([f"{name}: {count}" for name, count in cohort_counts.items()])
            n_features = prepared_df.shape[1] - 2

            prepared_message = (
                f"Dataset prepared successfully: {fileinfo[0]['name']}\n"
                f"Path used: {path}\n"
                f"Samples: {len(prepared_df)}\n"
                f"Cohorts detected: {cohorts.nunique()}\n"
                f"Cohort counts: {cohort_text}\n"
                f"Feature columns: {n_features}"
            )

            prepared_df_value.set(prepared_df.reset_index(drop=True))
            prepared_status_value.set(prepared_message)
            analysis_error_value.set("")
            go_to_step("outlier_step")

        except Exception as e:
            analysis_error_value.set(f"Preparation error: {e}")

    def _run_outlier_detection_for_current_mode():
        prepared_df = prepared_df_value.get()
        if prepared_df is None:
            raise ValueError("No prepared dataset is available for outlier detection.")

        mode = safe_input_value("outlier_mode", "by_cohort")
        if mode == "skip":
            outlier_results_value.set(None)
            outlier_status_value.set("Outlier detection was skipped.")
            return None

        results = run_outlier_detection(prepared_df, mode=mode, alpha=0.95)
        outlier_results_value.set(results)

        outlier_df = results["scores_df"]
        outlier_count = int(outlier_df["Outlier"].sum())
        cohort_outliers = (
            outlier_df.loc[outlier_df["Outlier"], "Cohort"].value_counts().to_dict()
            if outlier_count > 0
            else {}
        )
        cohort_outlier_text = (
            ", ".join([f"{k}: {v}" for k, v in cohort_outliers.items()])
            if cohort_outliers
            else "None"
        )

        notes_text = ""
        if results["notes"]:
            notes_text = "\nNotes:\n" + "\n".join(results["notes"])

        impute_text = ""
        if results["imputed_count"] > 0:
            impute_text = (
                f"\nMissing numeric values imputed for PCA only: {results['imputed_count']} cells"
            )

        status_message = (
            f"Outlier detection mode: {mode}\n"
            f"Total samples evaluated: {len(outlier_df)}\n"
            f"Detected outliers: {outlier_count}\n"
            f"Outliers by cohort: {cohort_outlier_text}"
            f"{impute_text}"
            f"{notes_text}"
        )

        outlier_status_value.set(status_message)
        return results

    @reactive.effect
    @reactive.event(input.run_outlier_detection)
    def _run_outlier_detection():
        try:
            outlier_status_value.set("Running outlier detection, please wait...")
            _run_outlier_detection_for_current_mode()
        except Exception as e:
            outlier_results_value.set(None)
            outlier_status_value.set(f"Outlier detection error: {e}")

    @reactive.effect
    @reactive.event(input.next_from_outlier)
    def _next_from_outlier():
        try:
            prepared_df = prepared_df_value.get()
            if prepared_df is None:
                raise ValueError("No prepared dataset is available.")

            mode = safe_input_value("outlier_mode", "by_cohort")
            remove_outliers = bool(safe_input_value("remove_detected_outliers", False))

            if mode == "skip":
                final_df = prepared_df.copy()
                final_message = (
                    "Outlier handling was skipped.\n"
                    f"Final samples kept: {len(final_df)}\n"
                    f"Feature columns: {final_df.shape[1] - 2}"
                )
            else:
                results = outlier_results_value.get()
                if results is None or results.get("mode") != mode:
                    results = _run_outlier_detection_for_current_mode()

                if results is None:
                    final_df = prepared_df.copy()
                    final_message = (
                        "Outlier handling was skipped.\n"
                        f"Final samples kept: {len(final_df)}\n"
                        f"Feature columns: {final_df.shape[1] - 2}"
                    )
                else:
                    outlier_mask = np.asarray(results["outlier_mask"], dtype=bool)
                    evaluated_df = results["input_df"].reset_index(drop=True)

                    if remove_outliers:
                        final_df = evaluated_df.loc[~outlier_mask].reset_index(drop=True)
                        removed_count = int(outlier_mask.sum())
                        final_message = (
                            f"Outlier handling mode: {mode}\n"
                            f"Detected outliers: {removed_count}\n"
                            f"Outliers removed: {removed_count}\n"
                            f"Final samples kept: {len(final_df)}\n"
                            f"Feature columns: {final_df.shape[1] - 2}"
                        )
                    else:
                        final_df = evaluated_df.copy()
                        final_message = (
                            f"Outlier handling mode: {mode}\n"
                            f"Detected outliers: {int(outlier_mask.sum())}\n"
                            f"Outliers removed: 0\n"
                            f"Final samples kept: {len(final_df)}\n"
                            f"Feature columns: {final_df.shape[1] - 2}"
                        )

            final_df_value.set(final_df)
            pca_results_value.set(None)
            plsda_results_value.set(None)
            eda_status_value.set(
                final_message + "\n\nEDA step will use this dataset for 3D PCA and 3D PLS-DA."
            )
            classification_results_value.set(None)
            classification_status_value.set("")
            go_to_step("eda_step")

        except Exception as e:
            outlier_status_value.set(f"Could not continue: {e}")

    @reactive.effect
    @reactive.event(input.step_state)
    def _compute_eda_results_once():
        if safe_input_value("step_state") != "eda_step":
            return

        final_df = final_df_value.get()
        if final_df is None:
            pca_results_value.set(None)
            plsda_results_value.set(None)
            return

        try:
            pca_results_value.set(run_pca_eda(final_df))
        except Exception:
            pca_results_value.set(None)

        try:
            plsda_results_value.set(run_plsda_eda(final_df))
        except Exception:
            plsda_results_value.set(None)

    @reactive.effect
    @reactive.event(input.next_from_eda)
    def _next_from_eda():
        final_df = final_df_value.get()
        if final_df is None:
            eda_status_value.set("No final dataset is available for EDA.")
            return

        classification_results_value.set(None)
        classification_status_value.set("")
        go_to_step("classification_step")

    @reactive.effect
    @reactive.event(input.run_classification)
    def _run_classification():
        try:
            final_df = final_df_value.get()
            if final_df is None:
                raise ValueError("No final dataset is available for classification.")

            classification_status_value.set("Running classification, please wait...")
            results = run_classification_suite(final_df, input)
            classification_results_value.set(results)

            summary_df = results["summary_df"]
            best_model = results["best_model_name"]
            classification_status_value.set(
                f"Classification completed successfully.\n"
                f"Selected models: {len(summary_df)}\n"
                f"Best model by test accuracy: {best_model}\n"
                f"Train samples: {results['train_size']}\n"
                f"Test samples: {results['test_size_count']}\n"
                f"Cohorts: {results['n_classes']}"
            )

            model_choices = summary_df["Model"].tolist()
            ui.update_selectize(
                "selected_model_name",
                choices={m: m for m in model_choices},
                selected=best_model,
            )
        except Exception as e:
            classification_results_value.set(None)
            classification_status_value.set(f"Classification error: {e}")

    @reactive.effect
    @reactive.event(input.next_from_classification)
    def _next_from_classification():
        final_df = final_df_value.get()
        classification_results = classification_results_value.get()

        if final_df is None:
            classification_status_value.set("No final dataset is available.")
            return

        if classification_results is None:
            classification_status_value.set(
                "Please run classification before continuing."
            )
            return

        best_row = classification_results["summary_df"].iloc[0]
        final_status_value.set(
            f"Final dataset ready.\n"
            f"Samples: {len(final_df)}\n"
            f"Cohorts: {final_df['Cohort'].nunique()}\n"
            f"Feature columns: {final_df.shape[1] - 2}\n"
            f"Best model: {best_row['Model']}\n"
            f"Best model accuracy: {best_row['Accuracy']:.4f}\n"
            f"Best model CV accuracy mean: {best_row['CV_Accuracy_Mean']:.4f}"
        )
        go_to_step("analysis_results")

    @render.download(
        filename="artificial_urine_composition.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    def download_samples():
        df = generated_df()
        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Artificial Urine")
        yield buffer.getvalue()

    @render.download(
        filename="final_analysis_dataset.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    def download_processed_analysis():
        df = final_df_value.get()
        if df is None:
            return
        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Analysis Ready Data")
        yield buffer.getvalue()

    @output
    @render.text
    def generation_error():
        if safe_input_value("step_state") != "generator":
            return ""
        try:
            generated_df()
            return ""
        except Exception as e:
            return f"Input error: {e}"

    @output
    @render.data_frame
    def artificial_urine_table():
        if safe_input_value("step_state") != "generator_results":
            return None
        try:
            df = generated_df()
            return render.DataGrid(df, width="100%", height="360px")
        except Exception:
            return None

    @output
    @render.text
    def analysis_error_text():
        return analysis_error_value.get()

    @output
    @render.text
    def prepared_status_text():
        return prepared_status_value.get()

    @output
    @render.text
    def outlier_status_text():
        msg = outlier_status_value.get()
        if msg:
            return msg
        return "Choose an outlier handling mode. You can skip this step or run outlier detection."

    @output
    @render.plot
    def outlier_plot():
        results = outlier_results_value.get()
        fig, ax = plt.subplots(figsize=(8.5, 6.5))

        if results is None:
            ax.text(
                0.5,
                0.5,
                "Run outlier detection to display the PCA score plot.",
                ha="center",
                va="center",
                fontsize=12,
                fontfamily=FONT_FAMILY,
            )
            ax.axis("off")
            return finalize_2d_figure(fig)

        score_df = results["scores_df"]
        unique_labels = list(pd.unique(score_df["Cohort"].astype(str)))
        color_lookup = make_cohort_color_lookup(unique_labels)

        for label in unique_labels:
            mask = score_df["Cohort"].astype(str) == label
            ax.scatter(
                score_df.loc[mask, "PC1"],
                score_df.loc[mask, "PC2"],
                color=color_lookup[label],
                alpha=0.75,
                label=str(label),
            )

        outlier_mask = score_df["Outlier"].to_numpy(dtype=bool)
        if np.any(outlier_mask):
            ax.scatter(
                score_df.loc[outlier_mask, "PC1"],
                score_df.loc[outlier_mask, "PC2"],
                s=120,
                facecolors="none",
                edgecolors="yellow",
                linewidths=2,
                label="Outliers",
            )

        for ellipse_spec in results["ellipse_specs"]:
            ellipse = Ellipse(
                xy=ellipse_spec["center"],
                width=ellipse_spec["width"],
                height=ellipse_spec["height"],
                angle=ellipse_spec["angle"],
                edgecolor=ellipse_spec["edgecolor"],
                facecolor="none",
                lw=2,
                linestyle="-",
            )
            ax.add_patch(ellipse)

        expl_var = results["expl_var"]
        ax.set_xlabel(
            f"PC1 ({expl_var[0] * 100:.2f}%)",
            fontfamily=FONT_FAMILY,
            fontsize=LABEL_SIZE,
            labelpad=10,
        )
        ax.set_ylabel(
            f"PC2 ({expl_var[1] * 100:.2f}%)",
            fontfamily=FONT_FAMILY,
            fontsize=LABEL_SIZE,
            labelpad=10,
        )

        ax.tick_params(axis="both", labelsize=TICK_SIZE)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily(FONT_FAMILY)

        ax.legend()
        return finalize_2d_figure(fig)

    @output
    @render.data_frame
    def outlier_table():
        results = outlier_results_value.get()
        if results is None:
            return None

        outlier_df = results["scores_df"].loc[results["scores_df"]["Outlier"]].copy()
        outlier_df = outlier_df.reset_index(drop=True)

        if outlier_df.empty:
            return render.DataGrid(
                pd.DataFrame({"Message": ["No outliers were detected."]}),
                width="100%",
                height="120px",
            )

        return render.DataGrid(outlier_df, width="100%", height="260px")

    @output
    @render.text
    def eda_status_text():
        final_df = final_df_value.get()
        if final_df is None:
            return "No dataset is available for EDA."

        base_text = eda_status_value.get()
        return (
            base_text
            + f"\n\nEDA dataset summary:\n"
            + f"Samples: {len(final_df)}\n"
            + f"Cohorts: {final_df['Cohort'].nunique()}\n"
            + f"Feature columns: {final_df.shape[1] - 2}"
        )

    @output
    @render.plot
    def eda_pca_plot():
        fig = plt.figure(figsize=(9.5, 7.5))
        ax = fig.add_subplot(111, projection="3d")
        final_df = final_df_value.get()

        if final_df is None:
            ax.text2D(0.5, 0.5, "No dataset is available for PCA.", transform=ax.transAxes, ha="center", va="center")
            ax.set_axis_off()
            return finalize_3d_figure(fig)

        try:
            pca_results = pca_results_value.get()
            if pca_results is None:
                raise ValueError("PCA results are not available.")

            score_df = pca_results["table"]
            expl_var = pca_results["expl_var"]

            unique_labels = list(pd.unique(score_df["Cohort"].astype(str)))
            color_lookup = make_cohort_color_lookup(unique_labels)

            for label in unique_labels:
                mask = score_df["Cohort"].astype(str) == label
                ax.scatter(
                    score_df.loc[mask, "PC1"],
                    score_df.loc[mask, "PC2"],
                    score_df.loc[mask, "PC3"],
                    color=color_lookup[label],
                    alpha=0.80,
                    label=str(label),
                    s=45,
                )

            ax.set_xlabel(
                f"PC1 ({expl_var[0] * 100:.2f}%)",
                fontfamily=FONT_FAMILY,
                fontsize=LABEL_SIZE,
                labelpad=14,
            )
            ax.set_ylabel(
                f"PC2 ({expl_var[1] * 100:.2f}%)",
                fontfamily=FONT_FAMILY,
                fontsize=LABEL_SIZE,
                labelpad=14,
            )
            ax.set_zlabel(
                f"PC3 ({expl_var[2] * 100:.2f}%)",
                fontfamily=FONT_FAMILY,
                fontsize=LABEL_SIZE,
                labelpad=10,
            )
            ax.tick_params(axis="both", labelsize=TICK_SIZE)
            ax.view_init(elev=22, azim=42)
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
        except Exception as e:
            ax.text2D(0.5, 0.5, f"PCA error:\n{e}", transform=ax.transAxes, ha="center", va="center")
            ax.set_axis_off()

        return finalize_3d_figure(fig)

    @output
    @render.data_frame
    def eda_pca_table():
        final_df = final_df_value.get()
        if final_df is None:
            return None

        try:
            pca_results = pca_results_value.get()
            if pca_results is None:
                raise ValueError("PCA results are not available.")
            return render.DataGrid(pca_results["table"], width="100%", height="240px")
        except Exception:
            return render.DataGrid(
                pd.DataFrame({"Message": ["PCA scores could not be calculated."]}),
                width="100%",
                height="120px",
            )

    @output
    @render.plot
    def eda_plsda_plot():
        fig = plt.figure(figsize=(9.5, 7.5))
        ax = fig.add_subplot(111, projection="3d")
        final_df = final_df_value.get()

        if final_df is None:
            ax.text2D(0.5, 0.5, "No dataset is available for PLS-DA.", transform=ax.transAxes, ha="center", va="center")
            ax.set_axis_off()
            return finalize_3d_figure(fig)

        try:
            plsda_results = plsda_results_value.get()
            if plsda_results is None:
                raise ValueError("PLS-DA results are not available.")

            score_df = plsda_results["table"]

            unique_labels = list(pd.unique(score_df["Cohort"].astype(str)))
            color_lookup = make_cohort_color_lookup(unique_labels)

            for label in unique_labels:
                mask = score_df["Cohort"].astype(str) == label
                ax.scatter(
                    score_df.loc[mask, "LV1"],
                    score_df.loc[mask, "LV2"],
                    score_df.loc[mask, "LV3"],
                    color=color_lookup[label],
                    alpha=0.80,
                    label=str(label),
                    s=45,
                )

            ax.set_xlabel("LV1", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=14)
            ax.set_ylabel("LV2", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=14)
            ax.set_zlabel("LV3", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
            ax.tick_params(axis="both", labelsize=TICK_SIZE)
            ax.view_init(elev=22, azim=42)
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
        except Exception as e:
            ax.text2D(0.5, 0.5, f"PLS-DA error:\n{e}", transform=ax.transAxes, ha="center", va="center")
            ax.set_axis_off()

        return finalize_3d_figure(fig)

    @output
    @render.data_frame
    def eda_plsda_table():
        final_df = final_df_value.get()
        if final_df is None:
            return None

        try:
            plsda_results = plsda_results_value.get()
            if plsda_results is None:
                raise ValueError("PLS-DA results are not available.")
            return render.DataGrid(plsda_results["table"], width="100%", height="240px")
        except Exception:
            return render.DataGrid(
                pd.DataFrame({"Message": ["PLS-DA scores could not be calculated."]}),
                width="100%",
                height="120px",
            )

    @output
    @render.text
    def classification_status_text():
        msg = classification_status_value.get()
        if msg:
            return msg
        return "Choose classification models and settings, then click 'Run classification'."

    @output
    @render.data_frame
    def classification_summary_table():
        results = classification_results_value.get()
        if results is None:
            return render.DataGrid(
                pd.DataFrame({"Message": ["No classification results yet."]}),
                width="100%",
                height="120px",
            )

        summary_df = results["summary_df"].copy()
        numeric_cols = [
            "Accuracy",
            "Precision_weighted",
            "Recall_weighted",
            "F1_weighted",
            "CV_Accuracy_Mean",
            "CV_Accuracy_SD",
            "ROC_AUC",
        ]
        for col in numeric_cols:
            summary_df[col] = summary_df[col].round(4)

        return render.DataGrid(summary_df, width="100%", height="280px")

    @output
    @render.plot
    def classification_comparison_plot():
        fig, ax = plt.subplots(figsize=(10, 6))
        results = classification_results_value.get()

        if results is None:
            ax.text(
                0.5,
                0.5,
                "Run classification to display model comparison.",
                ha="center",
                va="center",
            )
            ax.axis("off")
            return finalize_2d_figure(fig)

        summary_df = results["summary_df"]
        ax.bar(summary_df["Model"], summary_df["Accuracy"])
        ax.set_ylabel("Test Accuracy", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
        ax.set_xlabel("Model", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
        ax.tick_params(axis="x", rotation=25, labelsize=TICK_SIZE)
        ax.tick_params(axis="y", labelsize=TICK_SIZE)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily(FONT_FAMILY)

        return finalize_2d_figure(fig)

    @output
    @render.ui
    def selected_model_ui():
        results = classification_results_value.get()
        if results is None:
            return ui.input_selectize(
                "selected_model_name",
                "Model",
                choices={},
                selected=None,
            )

        model_names = results["summary_df"]["Model"].tolist()
        selected = safe_input_value("selected_model_name", results["best_model_name"])
        if selected not in model_names:
            selected = results["best_model_name"]

        return ui.input_selectize(
            "selected_model_name",
            "Model",
            choices={m: m for m in model_names},
            selected=selected,
        )

    @output
    @render.plot
    def classification_confusion_plot():
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        results = classification_results_value.get()

        if results is None:
            ax.text(
                0.5,
                0.5,
                "Run classification to display confusion matrix.",
                ha="center",
                va="center",
            )
            ax.axis("off")
            return finalize_2d_figure(fig)

        selected_model = safe_input_value("selected_model_name", results["best_model_name"])
        if selected_model not in results["confusion_data"]:
            selected_model = results["best_model_name"]

        cm_info = results["confusion_data"][selected_model]
        cm = cm_info["matrix"]
        labels = cm_info["labels"]

        im = ax.imshow(cm, aspect="auto")
        ax.set_title(selected_model, fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE)
        ax.set_xlabel("Predicted", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
        ax.set_ylabel("True", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontfamily=FONT_FAMILY)
        ax.set_yticklabels(labels, fontfamily=FONT_FAMILY)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        return finalize_2d_figure(fig)

    @output
    @render.plot
    def classification_roc_plot():
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        results = classification_results_value.get()

        if results is None:
            ax.text(
                0.5,
                0.5,
                "Run classification to display ROC/probability plot.",
                ha="center",
                va="center",
            )
            ax.axis("off")
            return finalize_2d_figure(fig)

        selected_model = safe_input_value("selected_model_name", results["best_model_name"])
        if selected_model not in results["roc_data"]:
            selected_model = results["best_model_name"]

        roc_info = results["roc_data"][selected_model]
        score_values = roc_info["score_values"]
        y_test = roc_info["y_test"]
        class_order = roc_info["class_order"]

        if score_values is None:
            ax.text(
                0.5,
                0.5,
                f"{selected_model} does not provide probability/decision scores for ROC plotting.",
                ha="center",
                va="center",
                wrap=True,
            )
            ax.axis("off")
            return finalize_2d_figure(fig)

        try:
            y_test_bin = label_binarize(y_test, classes=class_order)

            if len(class_order) == 2:
                if np.ndim(score_values) == 2 and score_values.shape[1] > 1:
                    scores_to_plot = np.ravel(score_values[:, 1])
                else:
                    scores_to_plot = np.ravel(score_values)

                y_true_binary = np.ravel(y_test_bin)

                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(y_true_binary, scores_to_plot)
                auc_value = roc_auc_score(y_true_binary, scores_to_plot)
                ax.plot(fpr, tpr, label=f"AUC = {auc_value:.4f}")
                ax.plot([0, 1], [0, 1], linestyle="--")
                ax.set_xlabel("False Positive Rate", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
                ax.set_ylabel("True Positive Rate", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
                ax.set_title(f"ROC Curve - {selected_model}", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE)
                ax.legend()
            else:
                mean_scores = (
                    score_values.mean(axis=1) if np.ndim(score_values) == 2 else score_values
                )
                ax.hist(mean_scores, bins=20)
                ax.set_title(
                    f"Score distribution - {selected_model}\n(Multiclass ROC AUC reported in summary table)",
                    fontfamily=FONT_FAMILY,
                    fontsize=LABEL_SIZE,
                )
                ax.set_xlabel("Model score", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
                ax.set_ylabel("Count", fontfamily=FONT_FAMILY, fontsize=LABEL_SIZE, labelpad=10)
        except Exception as e:
            ax.text(
                0.5,
                0.5,
                f"ROC/probability plot error:\n{e}",
                ha="center",
                va="center",
            )
            ax.axis("off")

        return finalize_2d_figure(fig)

    @output
    @render.text
    def final_status_text():
        return final_status_value.get()

    @output
    @render.data_frame
    def analysis_preview():
        df = final_df_value.get()
        if df is None:
            return None
        return render.DataGrid(df, width="100%", height="360px")


app = App(app_ui, server)