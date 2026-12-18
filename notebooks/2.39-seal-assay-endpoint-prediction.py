"""Predict binary activity for ToxCast, ChEMBL, and Moshkov assay endpoints.

Compares three feature modalities per endpoint:
- Morphology: Cell Painting profiles
- Fingerprint: Morgan ECFP4 (2048-bit, radius 2) from precomputed npz
- Combined: Concatenation of morphology + fingerprint features

ToxCast and ChEMBL compounds are matched to JUMP by JCP2022 IDs directly.
Moshkov compounds are matched via 14-char InChIKey connectivity layer
(InChI strings in the matrix → InChIKey via RDKit → first 14 chars).
Same CV fold splits are used across modalities for fair comparison.

Endpoint eligibility: >=100 compounds, >=20 active, >=20 inactive
(after intersecting with compounds that have both profiles and fingerprints).

Requires:
    data/interim/compound_featurization/morgan_fp.npz (from compound_properties.py)
    data/interim/jump_metadata_augmented.duckdb (ToxCast annotations + InChIKey map)
    data/external/targetannotations_singleproteins_jumpcompounds_all_5.csv (ChEMBL targets)
    data/external/Moshkov_data_assay_matrix_w_inchl_codes.csv (Moshkov assay labels)
    data/external/Moshkov_data_assay_metadata.csv (Moshkov assay names/types)

Usage:
    pixi run -e cheminformatics python notebooks/2.39-seal-assay-endpoint-prediction.py

    # Skip plots for faster iteration
    pixi run -e cheminformatics python notebooks/2.39-seal-assay-endpoint-prediction.py --skip-plots

Outputs: data/processed/assay-endpoint-prediction/{dataset}/
    - all_endpoint_results.csv: Per-endpoint, per-modality mean metrics
    - fold_results.csv: Per-fold detail
    - scatter_morphology_vs_combined.png: AUC comparison scatter
    - scatter_morphology_vs_fingerprint.png: AUC comparison scatter
    - summary.json: Aggregate stats and conclusions
"""

import time
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from jump_production.config import DEFAULT_DPI, EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from jump_production.io import load_profiles
from jump_production.summaries import index_files, write_summary

# =============================================================================
# Configuration
# =============================================================================

METADATA_DB = INTERIM_DATA_DIR / "jump_metadata_augmented.duckdb"
MORGAN_FP_FILE = INTERIM_DATA_DIR / "compound_featurization" / "morgan_fp.npz"
CHEMBL_TARGETS_FILE = EXTERNAL_DATA_DIR / "targetannotations_singleproteins_jumpcompounds_all_5.csv"
MOSHKOV_MATRIX_FILE = EXTERNAL_DATA_DIR / "Moshkov_data_assay_matrix_w_inchl_codes.csv"
MOSHKOV_METADATA_FILE = EXTERNAL_DATA_DIR / "Moshkov_data_assay_metadata.csv"
OUTPUT_DIR = PROCESSED_DATA_DIR / "assay-endpoint-prediction"

MIN_TOTAL_COMPOUNDS = 100
MIN_ACTIVE = 20
MIN_INACTIVE = 20

N_FOLDS = 5
RANDOM_STATE = 42
MODALITIES = ["cell_count", "morphology", "fingerprint", "combined"]

SOURCE_COLORS = {"toxcast": "#ff7f0e", "chembl": "#9467bd", "moshkov": "#2ca02c"}
SOURCE_MARKERS = {"toxcast": "o", "chembl": "s", "moshkov": "^"}
SOURCE_LABELS = {"toxcast": "ToxCast", "chembl": "ChEMBL", "moshkov": "Moshkov"}

app = typer.Typer()


# =============================================================================
# Data Loading
# =============================================================================


def load_morgan_fingerprints() -> dict[str, np.ndarray]:
    """Load precomputed Morgan fingerprints (2048-bit, radius 2) from npz."""
    data = np.load(MORGAN_FP_FILE, allow_pickle=True)
    jcp_ids = data["jcp2022"]
    fps = data["fingerprints"]
    valid_mask = data["valid_mask"]

    valid_fps = fps[valid_mask].astype(np.float32)
    valid_ids = jcp_ids[valid_mask]

    fp_dict = {jcp: valid_fps[i] for i, jcp in enumerate(valid_ids)}
    logger.info(f"Loaded Morgan FPs: {len(fp_dict):,} valid compounds (of {len(jcp_ids):,} total)")
    return fp_dict


def load_cell_counts(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Load Metadata_median_cell_count per JCP2022 from compound_metadata."""
    df = con.execute(
        "SELECT Metadata_JCP2022 AS jcp, Metadata_median_cell_count AS cc "
        "FROM compound_metadata WHERE Metadata_median_cell_count IS NOT NULL"
    ).df()
    cc = dict(zip(df["jcp"], df["cc"].astype(float)))
    logger.info(f"Loaded median_cell_count: {len(cc):,} compounds")
    return cc


def load_toxcast_endpoints(
    con: duckdb.DuckDBPyConnection,
    eligible_jcp: set[str],
    min_total: int,
    min_active: int,
    min_inactive: int,
) -> dict[str, pd.DataFrame]:
    """Load ToxCast assay endpoints, filtered to eligible compounds and criteria."""
    df = con.execute("""
        SELECT Metadata_JCP2022 as JCP2022,
               Metadata_txcst_assay as assay,
               Metadata_txcst_active as label
        FROM toxcast_annotations
    """).df()

    # Filter to eligible compounds
    df = df[df["JCP2022"].isin(eligible_jcp)]

    endpoints = {}
    for assay, group in df.groupby("assay"):
        n_active = (group["label"] == 1).sum()
        n_inactive = (group["label"] == 0).sum()
        n_total = len(group)
        if n_total >= min_total and n_active >= min_active and n_inactive >= min_inactive:
            endpoints[assay] = group[["JCP2022", "label"]].reset_index(drop=True)

    logger.info(f"ToxCast: {len(endpoints)} assays meet criteria (of {df['assay'].nunique()} total)")
    return endpoints


def load_chembl_endpoints(
    eligible_jcp: set[str],
    min_total: int,
    min_active: int,
    min_inactive: int,
) -> dict[str, pd.DataFrame]:
    """Load ChEMBL protein target endpoints from wide-format CSV."""
    df = pd.read_csv(CHEMBL_TARGETS_FILE)
    df = df.rename(columns={"JUMP_ID": "JCP2022"})

    # Filter to eligible compounds
    df = df[df["JCP2022"].isin(eligible_jcp)]

    uniprot_cols = [c for c in df.columns if c not in ("JCP2022", "Standardized_SMILES")]

    endpoints = {}
    for col in uniprot_cols:
        subset = df[["JCP2022", col]].dropna(subset=[col]).copy()
        subset = subset.rename(columns={col: "label"})
        subset["label"] = subset["label"].astype(int)

        n_active = (subset["label"] == 1).sum()
        n_inactive = (subset["label"] == 0).sum()
        n_total = len(subset)
        if n_total >= min_total and n_active >= min_active and n_inactive >= min_inactive:
            endpoints[col] = subset[["JCP2022", "label"]].reset_index(drop=True)

    logger.info(f"ChEMBL: {len(endpoints)} targets meet criteria (of {len(uniprot_cols)} total)")
    return endpoints


def load_moshkov_endpoints(
    con: duckdb.DuckDBPyConnection,
    eligible_jcp: set[str],
    min_total: int,
    min_active: int,
    min_inactive: int,
) -> dict[str, pd.DataFrame]:
    """Load Moshkov assay endpoints, matched to JUMP via 14-char InChIKey.

    The matrix is keyed by InChI strings (column `InChICode_standardised`).
    We convert each to InChIKey via RDKit and join on the 14-char connectivity
    layer against JUMP compound InChIKeys. Endpoint labels are 0/1/NaN.

    Returns {} when the Moshkov files are absent (they are not in team S3), so
    the caller can run ToxCast/ChEMBL endpoints without failing.
    """
    if not (MOSHKOV_MATRIX_FILE.exists() and MOSHKOV_METADATA_FILE.exists()):
        logger.warning(
            f"Moshkov files not found ({MOSHKOV_MATRIX_FILE.name}, {MOSHKOV_METADATA_FILE.name}); "
            "skipping Moshkov endpoints. These files are not in team S3; "
            "provide them in data/external/ to include Moshkov assays."
        )
        return {}

    from rdkit import RDLogger
    from rdkit.Chem.inchi import InchiToInchiKey

    RDLogger.DisableLog("rdApp.*")

    matrix = pd.read_csv(MOSHKOV_MATRIX_FILE)
    meta = pd.read_csv(MOSHKOV_METADATA_FILE)
    assay_name_map = dict(zip(meta["PUMA_ASSAY_ID"].astype(str), meta["ASSAY_NAME"].astype(str)))

    # InChI → InChIKey14
    def _inchi_to_ik14(inchi: str) -> str | None:
        if not isinstance(inchi, str) or not inchi.startswith("InChI="):
            return None
        try:
            ik = InchiToInchiKey(inchi)
            return ik[:14] if ik else None
        except Exception:
            return None

    ik14_series = matrix["InChICode_standardised"].apply(_inchi_to_ik14)
    n_with_ik = ik14_series.notna().sum()
    logger.info(f"Moshkov: {n_with_ik:,}/{len(matrix):,} compounds got InChIKey14")

    # Map ik14 → JCP2022 via JUMP metadata
    jump = con.execute(
        "SELECT Metadata_JCP2022 AS JCP2022, Metadata_InChIKey AS inchikey "
        "FROM compound WHERE Metadata_InChIKey IS NOT NULL"
    ).df()
    jump["ik14"] = jump["inchikey"].str[:14]
    ik14_to_jcp = dict(zip(jump["ik14"], jump["JCP2022"]))

    jcp_series = ik14_series.map(ik14_to_jcp)
    matrix = matrix.assign(ik14=ik14_series, JCP2022=jcp_series)
    n_matched = matrix["JCP2022"].notna().sum()
    logger.info(f"Moshkov: matched {n_matched:,}/{len(matrix):,} compounds to JUMP JCP2022")

    matrix = matrix.dropna(subset=["JCP2022"])
    matrix = matrix[matrix["JCP2022"].isin(eligible_jcp)]
    logger.info(f"Moshkov: {len(matrix):,} compounds eligible (profile ∩ fingerprint)")

    assay_cols = [c for c in matrix.columns if c not in ("smiles", "InChICode_standardised", "ik14", "JCP2022")]

    endpoints = {}
    for col in assay_cols:
        subset = matrix[["JCP2022", col]].dropna(subset=[col]).copy()
        # Drop duplicates: if same JCP2022 appears (different InChI variants), keep first
        subset = subset.drop_duplicates(subset="JCP2022")
        subset = subset.rename(columns={col: "label"})
        subset["label"] = subset["label"].astype(int)

        n_active = (subset["label"] == 1).sum()
        n_inactive = (subset["label"] == 0).sum()
        n_total = len(subset)
        if n_total >= min_total and n_active >= min_active and n_inactive >= min_inactive:
            # Use assay name (with PUMA ID prefix to keep uniqueness)
            display_name = f"{col}:{assay_name_map.get(col, col)}"
            endpoints[display_name] = subset[["JCP2022", "label"]].reset_index(drop=True)

    logger.info(f"Moshkov: {len(endpoints)} assays meet criteria (of {len(assay_cols)} total)")
    return endpoints


# =============================================================================
# Feature Extraction
# =============================================================================


def get_features_multi(
    adata,
    endpoint_df: pd.DataFrame,
    fp_dict: dict[str, np.ndarray],
    cellcount_dict: dict[str, float],
) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    """Extract features for cell_count, morphology, fingerprint, combined modalities.

    Uses the intersection of compounds with both morphology profiles and valid
    fingerprints. All four modalities use the SAME compound set and ordering.
    Compounds missing median_cell_count are dropped.
    """
    profile_jcp = adata.obs["JCP2022"].values
    profile_idx = {k: i for i, k in enumerate(profile_jcp)}

    matched_jcp = list(endpoint_df["JCP2022"])
    label_map = endpoint_df.set_index("JCP2022")["label"]

    # Intersection: must have profile, fingerprint, AND cell count
    common_jcp = [
        jcp for jcp in matched_jcp
        if jcp in profile_idx and jcp in fp_dict and jcp in cellcount_dict
    ]

    if not common_jcp:
        return {}

    # Extract morphology
    morph_indices = [profile_idx[jcp] for jcp in common_jcp]
    X_morph = adata.X[morph_indices].astype(np.float32)

    # Extract fingerprints
    X_fp = np.stack([fp_dict[jcp] for jcp in common_jcp], axis=0)

    # Extract cell count (1 feature)
    X_cc = np.array([cellcount_dict[jcp] for jcp in common_jcp], dtype=np.float32).reshape(-1, 1)

    # Combined (morphology + fingerprint)
    X_combined = np.concatenate([X_morph, X_fp], axis=1)

    # Labels
    y = label_map.loc[common_jcp].values.astype(np.int32)

    # Filter compounds with zero-norm morphology
    morph_norms = np.linalg.norm(X_morph, axis=1)
    valid_mask = morph_norms > 0
    if not valid_mask.all():
        X_morph = X_morph[valid_mask]
        X_fp = X_fp[valid_mask]
        X_cc = X_cc[valid_mask]
        X_combined = X_combined[valid_mask]
        y = y[valid_mask]
        common_jcp = [jcp for jcp, v in zip(common_jcp, valid_mask) if v]

    return {
        "cell_count": (X_cc, y, common_jcp),
        "morphology": (X_morph, y, common_jcp),
        "fingerprint": (X_fp, y, common_jcp),
        "combined": (X_combined, y, common_jcp),
    }


# =============================================================================
# Classification Model Training
# =============================================================================


def train_classification_cv(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = N_FOLDS,
    fold_indices: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Train classification model with stratified K-fold CV."""
    if fold_indices is None:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        fold_indices = list(skf.split(X, y))

    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(fold_indices):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Model
        model = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=6,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbose=0,
        )
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        # Baseline
        baseline = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)
        baseline.fit(X_train, y_train)
        y_pred_baseline_proba = baseline.predict_proba(X_test)[:, 1]

        fold_result = {
            "fold": fold_idx + 1,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "model_auc": roc_auc_score(y_test, y_pred_proba),
            "model_f1": f1_score(y_test, y_pred),
            "baseline_auc": roc_auc_score(y_test, y_pred_baseline_proba),
        }
        fold_results.append(fold_result)

    results_df = pd.DataFrame(fold_results)
    summary = {
        "model_auc_mean": results_df["model_auc"].mean(),
        "model_auc_std": results_df["model_auc"].std(),
        "model_f1_mean": results_df["model_f1"].mean(),
        "model_f1_std": results_df["model_f1"].std(),
        "baseline_auc_mean": results_df["baseline_auc"].mean(),
    }

    return {"fold_results": results_df, "summary": summary}


# =============================================================================
# Visualization
# =============================================================================


def plot_auc_survival_by_source(
    results_df: pd.DataFrame,
    output_dir: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Survival curves: # assays with AUC >= threshold, per feature set, per source.

    One panel per dataset (ToxCast, ChEMBL, Moshkov); one line per feature set.
    This is robust to the skew of median AUC (we do not expect most endpoints to
    be predictable) — it shows how many endpoints clear each AUC bar.
    """
    modality_colors = {
        "cell_count": "#2ca02c",
        "morphology": "#1f77b4",
        "fingerprint": "#ff7f0e",
        "combined": "#9467bd",
    }
    modality_labels = {
        "cell_count": "Cell Count",
        "morphology": "Morphology",
        "fingerprint": "Fingerprint",
        "combined": "Combined",
    }
    thresholds = np.linspace(0.5, 1.0, 101)
    sources = ["toxcast", "chembl", "moshkov"]

    fig, axes = plt.subplots(1, len(sources), figsize=(6.0 * len(sources), 4.2))
    for ax, source in zip(axes, sources):
        src_df = results_df[results_df["source"] == source]
        n_assays = src_df["endpoint"].nunique()
        for modality in MODALITIES:
            aucs = src_df[src_df["modality"] == modality]["auc_mean"].values
            counts = [(aucs >= t).sum() for t in thresholds]
            ax.plot(
                thresholds, counts,
                color=modality_colors[modality],
                label=modality_labels[modality],
                linewidth=1.8,
            )
        ax.axvline(x=0.80, color="red", linestyle="--", alpha=0.6, label="AUC = 0.80")
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel("AUC threshold")
        ax.set_ylabel("Number of assays with AUC ≥ threshold")
        ax.set_title(f"{SOURCE_LABELS[source]} (n={n_assays} assays)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Assay-prediction AUC survival: # assays exceeding threshold, per feature set",
        fontsize=12,
    )
    plt.tight_layout()
    for ext in ("png", "pdf"):
        out = output_dir / f"auc_survival_by_source.{ext}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved: {out}")
    plt.close(fig)


def plot_modality_scatter(
    results_wide: pd.DataFrame,
    x_modality: str,
    y_modality: str,
    metric: str,
    output_dir: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Scatter plot comparing two modalities across endpoints."""
    x_col = f"{metric}_{x_modality}"
    y_col = f"{metric}_{y_modality}"

    fig, ax = plt.subplots(figsize=(7, 7))

    for source in ["toxcast", "chembl", "moshkov"]:
        mask = results_wide["source"] == source
        subset = results_wide[mask]
        if subset.empty:
            continue
        ax.scatter(
            subset[x_col],
            subset[y_col],
            c=SOURCE_COLORS[source],
            marker=SOURCE_MARKERS[source],
            label=f"{SOURCE_LABELS[source]} (n={len(subset)})",
            alpha=0.7,
            s=40,
            edgecolors="white",
            linewidths=0.5,
        )

    # Diagonal
    lims = [
        min(results_wide[x_col].min(), results_wide[y_col].min()) - 0.02,
        max(results_wide[x_col].max(), results_wide[y_col].max()) + 0.02,
    ]
    ax.plot(lims, lims, "k--", alpha=0.4, zorder=0)
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    # Annotate outliers (|diff| > 0.05)
    diff = results_wide[y_col] - results_wide[x_col]
    outliers = results_wide[diff.abs() > 0.05]
    for _, row in outliers.iterrows():
        label = row["endpoint"]
        # Truncate long names
        if len(label) > 25:
            label = label[:22] + "..."
        ax.annotate(
            label,
            (row[x_col], row[y_col]),
            fontsize=5,
            alpha=0.7,
            xytext=(3, 3),
            textcoords="offset points",
        )

    # Baseline reference
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.3)
    ax.axvline(x=0.5, color="gray", linestyle=":", alpha=0.3)

    modality_labels = {
        "cell_count": "Cell Count",
        "morphology": "Morphology",
        "fingerprint": "Fingerprint",
        "combined": "Combined",
    }
    metric_label = "AUC" if "auc" in metric else metric.upper()
    ax.set_xlabel(f"{metric_label} — {modality_labels[x_modality]}")
    ax.set_ylabel(f"{metric_label} — {modality_labels[y_modality]}")
    ax.set_title(f"{modality_labels[x_modality]} vs {modality_labels[y_modality]}: per-endpoint {metric_label}")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_aspect("equal")

    plt.tight_layout()
    filename = f"scatter_{x_modality}_vs_{y_modality}.png"
    fig.savefig(output_dir / filename, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {output_dir / filename}")


# =============================================================================
# Main
# =============================================================================


@app.command()
def main(
    dataset: str = typer.Option(
        "compound_no_source7",
        "--dataset",
        "-d",
        help="Dataset name for morphology profiles",
    ),
    output_dir: Path | None = typer.Option(None, "--output", "-o", help="Output directory"),
    dpi: int = typer.Option(DEFAULT_DPI, "--dpi", help="DPI for saved figures"),
    skip_plots: bool = typer.Option(False, "--skip-plots", help="Skip generating plots"),
    n_splits: int = typer.Option(N_FOLDS, "--n-splits", help="Number of CV folds"),
    min_compounds: int = typer.Option(MIN_TOTAL_COMPOUNDS, "--min-compounds"),
    min_active: int = typer.Option(MIN_ACTIVE, "--min-active"),
    min_inactive: int = typer.Option(MIN_INACTIVE, "--min-inactive"),
    moshkov_min_compounds: int = typer.Option(30, "--moshkov-min-compounds",
        help="Relaxed compound threshold for Moshkov assays (JUMP×LINCS overlap is small)"),
    moshkov_min_active: int = typer.Option(5, "--moshkov-min-active"),
    moshkov_min_inactive: int = typer.Option(5, "--moshkov-min-inactive"),
) -> None:
    """Predict binary activity for ToxCast assays and ChEMBL targets."""
    if output_dir is None:
        output_dir = OUTPUT_DIR / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output: {output_dir}")

    # Check required files (Moshkov files are optional - see load_moshkov_endpoints)
    for f, desc in [
        (METADATA_DB, "Metadata database"),
        (MORGAN_FP_FILE, "Morgan fingerprint file"),
        (CHEMBL_TARGETS_FILE, "ChEMBL targets file"),
    ]:
        if not f.exists():
            logger.error(f"{desc} not found: {f}")
            raise typer.Exit(1)

    # 1. Load shared resources
    logger.info("Loading Cell Painting profiles...")
    adata = load_profiles(dataset, level="perturbation")
    profile_jcp = set(adata.obs["JCP2022"].values)
    logger.info(f"Profiles: {adata.n_obs:,} compounds, {adata.n_vars:,} features")

    logger.info("Loading Morgan fingerprints...")
    fp_dict = load_morgan_fingerprints()

    # 2. Load endpoints + cell counts (single connection)
    metadata_con = duckdb.connect(str(METADATA_DB), read_only=True)
    try:
        cellcount_dict = load_cell_counts(metadata_con)
        eligible_jcp = profile_jcp & set(fp_dict.keys()) & set(cellcount_dict.keys())
        logger.info(
            f"Eligible compounds (profiles ∩ fingerprints ∩ cell_count): {len(eligible_jcp):,}"
        )
        toxcast_endpoints = load_toxcast_endpoints(
            metadata_con,
            eligible_jcp,
            min_compounds,
            min_active,
            min_inactive,
        )
        moshkov_endpoints = load_moshkov_endpoints(
            metadata_con,
            eligible_jcp,
            moshkov_min_compounds,
            moshkov_min_active,
            moshkov_min_inactive,
        )
    finally:
        metadata_con.close()

    chembl_endpoints = load_chembl_endpoints(eligible_jcp, min_compounds, min_active, min_inactive)

    all_endpoints = []
    for name, df in toxcast_endpoints.items():
        all_endpoints.append((name, "toxcast", df))
    for name, df in chembl_endpoints.items():
        all_endpoints.append((name, "chembl", df))
    for name, df in moshkov_endpoints.items():
        all_endpoints.append((name, "moshkov", df))

    logger.info(f"Total endpoints to train: {len(all_endpoints)}")

    # 3. Training loop
    all_results = []
    all_fold_results = []

    t_loop_start = time.time()
    for i, (endpoint_name, source, endpoint_df) in enumerate(all_endpoints):
        t0 = time.time()
        logger.info(
            f"[{i + 1}/{len(all_endpoints)}] {endpoint_name} ({source}, {len(endpoint_df)} compounds in endpoint)"
        )

        modality_features = get_features_multi(adata, endpoint_df, fp_dict, cellcount_dict)
        t_feat = time.time()
        logger.info(f"  Feature extraction: {t_feat - t0:.1f}s")
        if not modality_features:
            logger.warning("  No valid compounds, skipping")
            continue

        X_morph, y, _ = modality_features["morphology"]
        n_active = int((y == 1).sum())
        n_inactive = int((y == 0).sum())
        n_total = len(y)
        logger.info(f"  Compounds: {n_total} ({n_active} active, {n_inactive} inactive), features: {X_morph.shape[1]}")

        # Re-check criteria after feature extraction (zero-norm filtering may reduce counts).
        # Moshkov uses relaxed thresholds because of the small JUMP×LINCS compound overlap.
        if source == "moshkov":
            mc, ma, mi = moshkov_min_compounds, moshkov_min_active, moshkov_min_inactive
        else:
            mc, ma, mi = min_compounds, min_active, min_inactive
        if n_total < mc or n_active < ma or n_inactive < mi:
            logger.warning(
                f"  Skipping: below threshold after filtering "
                f"({n_total} compounds, {n_active} active, {n_inactive} inactive)"
            )
            continue

        # Shared fold indices
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        fold_indices = list(skf.split(X_morph, y))

        for modality in MODALITIES:
            t_mod = time.time()
            X, y_mod, _ = modality_features[modality]
            results = train_classification_cv(X, y_mod, n_splits, fold_indices=fold_indices)
            logger.info(
                f"  {modality}: AUC={results['summary']['model_auc_mean']:.3f} "
                f"F1={results['summary']['model_f1_mean']:.3f} ({time.time() - t_mod:.1f}s)"
            )

            s = results["summary"]
            all_results.append(
                {
                    "endpoint": endpoint_name,
                    "source": source,
                    "modality": modality,
                    "auc_mean": s["model_auc_mean"],
                    "auc_std": s["model_auc_std"],
                    "f1_mean": s["model_f1_mean"],
                    "f1_std": s["model_f1_std"],
                    "baseline_auc_mean": s["baseline_auc_mean"],
                    "n_compounds": n_total,
                    "n_active": n_active,
                    "n_inactive": n_inactive,
                }
            )

            # Fold-level detail
            fold_df = results["fold_results"].copy()
            fold_df["endpoint"] = endpoint_name
            fold_df["source"] = source
            fold_df["modality"] = modality
            all_fold_results.append(fold_df)

        elapsed = time.time() - t_loop_start
        logger.info(f"  Done endpoint {i + 1}/{len(all_endpoints)} (total elapsed: {elapsed:.0f}s)")

    # 4. Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(output_dir / "all_endpoint_results.csv", index=False)
    logger.info(f"Saved: {output_dir / 'all_endpoint_results.csv'} ({len(results_df)} rows)")

    fold_results_df = pd.concat(all_fold_results, ignore_index=True)
    fold_results_df.to_csv(output_dir / "fold_results.csv", index=False)
    logger.info(f"Saved: {output_dir / 'fold_results.csv'}")

    # 5. Pivot for comparison plots
    results_wide = results_df.pivot_table(
        index=["endpoint", "source", "n_compounds", "n_active", "n_inactive"],
        columns="modality",
        values=["auc_mean", "f1_mean"],
    ).reset_index()
    # Flatten column names
    results_wide.columns = [f"{val}_{mod}" if mod else val for val, mod in results_wide.columns]

    # 6. Plots
    if not skip_plots and len(results_wide) > 0:
        logger.info("Generating comparison plots...")
        plot_auc_survival_by_source(results_df, output_dir, dpi)
        plot_modality_scatter(results_wide, "morphology", "combined", "auc_mean", output_dir, dpi)
        plot_modality_scatter(results_wide, "morphology", "fingerprint", "auc_mean", output_dir, dpi)

    # 7. Summary
    summary = {
        "task": "Binary activity prediction across ToxCast assays and ChEMBL protein targets",
        "filtering_criteria": {
            "min_total_compounds": min_compounds,
            "min_active": min_active,
            "min_inactive": min_inactive,
        },
        "n_endpoints": {
            "toxcast": len([e for e in all_endpoints if e[1] == "toxcast"]),
            "chembl": len([e for e in all_endpoints if e[1] == "chembl"]),
            "moshkov": len([e for e in all_endpoints if e[1] == "moshkov"]),
            "total": len(all_endpoints),
        },
        "n_trained": len(results_df["endpoint"].unique()),
    }

    if len(results_df) > 0:
        for modality in MODALITIES:
            mod_df = results_df[results_df["modality"] == modality]
            summary[f"median_auc_{modality}"] = float(mod_df["auc_mean"].median())
            summary[f"mean_auc_{modality}"] = float(mod_df["auc_mean"].mean())

        # Per-source breakdown (so ToxCast/ChEMBL/Moshkov can be read separately)
        summary["per_source"] = {}
        for src in sorted(results_df["source"].unique()):
            src_block: dict[str, float | int] = {
                "n_endpoints": int(results_df[results_df["source"] == src]["endpoint"].nunique()),
            }
            for modality in MODALITIES:
                sub = results_df[(results_df["source"] == src) & (results_df["modality"] == modality)]
                if len(sub):
                    src_block[f"median_auc_{modality}"] = float(sub["auc_mean"].median())
                    src_block[f"mean_auc_{modality}"] = float(sub["auc_mean"].mean())
            summary["per_source"][src] = src_block

        # Win counts: which modality has highest AUC per endpoint
        if len(results_wide) > 0:
            auc_cols = [f"auc_mean_{m}" for m in MODALITIES]
            existing_auc_cols = [c for c in auc_cols if c in results_wide.columns]
            if existing_auc_cols:
                winner = results_wide[existing_auc_cols].idxmax(axis=1)
                win_counts = winner.value_counts().to_dict()
                summary["win_counts"] = {k.replace("auc_mean_", ""): int(v) for k, v in win_counts.items()}

    write_summary(
        output_dir / "summary.json",
        description=(
            "Binary activity prediction across ToxCast assays, ChEMBL protein targets, and Moshkov "
            "assay endpoints, comparing three feature modalities (Cell Painting morphology, Morgan "
            "fingerprint, and their concatenation) under shared stratified 5-fold cross-validation. "
            "Produces per-endpoint and per-fold metric tables plus modality-comparison scatter plots."
        ),
        numbers=summary,
        files=index_files(output_dir),
    )
    logger.info(f"Saved: {output_dir / 'summary.json'}")

    # Log conclusions
    logger.info("\n=== Summary ===")
    logger.info(f"Trained on {summary['n_trained']} endpoints")
    for modality in MODALITIES:
        key = f"median_auc_{modality}"
        if key in summary:
            logger.info(f"  {modality}: median AUC = {summary[key]:.3f}")
    if "win_counts" in summary:
        logger.info(f"  Win counts: {summary['win_counts']}")

    logger.success(f"\nAssay endpoint prediction complete: {output_dir}")


if __name__ == "__main__":
    app()
