from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from PySide6.QtCore import Qt, QThread, Signal, QPoint
from PySide6.QtGui import QFont, QColor, QPixmap, QPainter, QTextDocument, QAbstractTextDocumentLayout
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QStyle,
    QStyleOptionHeader,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    import joblib
except Exception as e:
    raise RuntimeError("joblib is required: pip install joblib") from e

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False


SCRIPT_DIR = Path(__file__).resolve().parent


MODEL_PATH = SCRIPT_DIR / "CatBoost_best_model_catboost.pkl"
DATA_PATH = SCRIPT_DIR / "data.xlsx"
IMAGE_PATH = SCRIPT_DIR / "axial_stiffness_schematic.png"

N_STEP = 1
T_STEP = 1
H_STEP = 50

DEFAULT_TOLERANCE_PERCENT = 3.0
GLOBAL_TOP_N = 10
PER_TYPE_TOP_N = 3

STEEL_DENSITY_KG_M3 = 7850.0


DEFAULT_FEATURE_COLS = ["b", "d", "hr", "n", "t", "h"]


BLUE = "#4F9FD1"
BLUE_DARK = "#367FAB"
BLUE_SOFT = "#EAF4FA"
ORANGE = "#E98A3F"
ORANGE_SOFT = "#FFF4EA"
DARK = "#223646"
GRAY = "#6F7F8C"
LIGHT_BG = "#EEF3F6"
BORDER = "#D5E0E7"
WHITE = "#FFFFFF"
TABLE_HEAD = "#E8F0F5"


KSF_HTML = "<i>k</i><sub><i>s,F</i></sub>"
KSF_PLAIN = "k_s,F"


def normalize_columns(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    required = ["l", "b", "d", "hr", "n", "t", "h", "ksF"]

    alias_map = {
        "l": ["l", "L", "型号", "波形型号", "波长", "model", "type"],
        "b": ["b", "B", "纵向子板长度"],
        "d": ["d", "D", "斜向子板纵向投影长度", "斜板投影长度"],
        "hr": ["hr", "h_r", "HR", "波纹深度"],
        "n": ["n", "N", "波纹数量", "波纹数"],
        "t": ["t", "T", "板厚"],
        "h": ["h", "H", "板高"],
        "ksF": ["ksF", "ks,F", "k_s,F", "k_{s,F}", "k", "K", "刚度", "弯曲刚度", "轴向刚度", "stiffness", "axial stiffness"],
    }

    lower_map = {str(c).lower(): c for c in df.columns}
    rename_map = {}
    used = set()

    for target, aliases in alias_map.items():
        if target in df.columns:
            continue

        for alias in aliases:
            original = lower_map.get(str(alias).lower())
            if original is not None and original not in used:
                rename_map[original] = target
                used.add(original)
                break

    df = df.rename(columns=rename_map)


    if not set(required).issubset(df.columns) and df.shape[1] >= 8:
        first8 = list(df.columns[:8])
        df = df.rename(columns={first8[i]: required[i] for i in range(8)})

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Database missing required columns: {missing}\n"
            f"Current columns: {list(df.columns)}"
        )

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = (
        df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=required)
        .reset_index(drop=True)
    )

    return df


def read_database(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Database not found:\n{path}")

    if path.suffix.lower() not in {".xlsx", ".xls"}:
        raise ValueError("Please select an Excel database file.")

    df = pd.read_excel(path, sheet_name=0)
    return normalize_columns(df)


def build_type_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for l_value, g in df.groupby("l", sort=True):
        geom = g[["b", "d", "hr"]].drop_duplicates()

        if len(geom) != 1:
            raise ValueError(
                f"Type l={l_value:g} corresponds to {len(geom)} different "
                "(b,d,hr) geometries. Please check the database."
            )

        b = float(geom.iloc[0]["b"])
        d = float(geom.iloc[0]["d"])
        hr = float(geom.iloc[0]["hr"])

        h_min_raw = float(g["h"].min())
        h_max_raw = float(g["h"].max())


        h_min = int(math.ceil(h_min_raw / H_STEP) * H_STEP)
        h_max = int(math.floor(h_max_raw / H_STEP) * H_STEP)

        if h_min > h_max:
            raise ValueError(
                f"No valid h values remain for l={l_value:g} after applying "
                f"the {H_STEP}-mm search step."
            )

        rows.append({
            "l": int(round(float(l_value))),
            "b": b,
            "d": d,
            "hr": hr,
            "n_min": int(math.ceil(float(g["n"].min()))),
            "n_max": int(math.floor(float(g["n"].max()))),
            "t_min": int(math.ceil(float(g["t"].min()))),
            "t_max": int(math.floor(float(g["t"].max()))),
            "h_min": h_min,
            "h_max": h_max,
            "database_ksF_min": float(g["ksF"].min()),
            "database_ksF_max": float(g["ksF"].max()),
        })

    return pd.DataFrame(rows).sort_values("l").reset_index(drop=True)


def load_model_file(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Model file not found:\n{path}")

    suffix = path.suffix.lower()

    if suffix in {".pkl", ".joblib"}:
        return joblib.load(path)

    if suffix == ".cbm":
        if not CATBOOST_AVAILABLE:
            raise RuntimeError("catboost is not installed.")
        model = CatBoostRegressor()
        model.load_model(str(path))
        return model

    raise ValueError(
        "Unsupported model file.\n"
        "Supported formats: .pkl / .joblib / .cbm"
    )

def infer_model_feature_cols(model: Any) -> List[str]:
    candidates = [model]


    if hasattr(model, "named_steps"):
        try:
            if "model" in model.named_steps:
                candidates.append(model.named_steps["model"])
        except Exception:
            pass


    for attr in ["model", "_model", "estimator", "regressor"]:
        try:
            obj = getattr(model, attr, None)
            if obj is not None:
                candidates.append(obj)
        except Exception:
            pass

    for obj in candidates:
        try:
            names = getattr(obj, "feature_names_in_", None)
            if names is not None:
                names = [str(x) for x in list(names)]
                if names:
                    return names
        except Exception:
            pass

    return DEFAULT_FEATURE_COLS.copy()


def add_material_usage(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    b = out["b"].to_numpy(float)
    d = out["d"].to_numpy(float)
    hr = out["hr"].to_numpy(float)
    n = out["n"].to_numpy(float)
    t = out["t"].to_numpy(float)
    h = out["h"].to_numpy(float)

    inclined_actual = np.sqrt(d ** 2 + hr ** 2)
    developed_one = 2.0 * b + 2.0 * inclined_actual
    developed_total = developed_one * n

    volume_mm3 = developed_total * h * t
    volume_m3 = volume_mm3 * 1e-9
    mass_kg = volume_m3 * STEEL_DENSITY_KG_M3

    out["inclined_subpanel_actual_length_mm"] = inclined_actual
    out["developed_length_one_corrugation_mm"] = developed_one
    out["developed_length_total_mm"] = developed_total
    out["volume_mm3"] = volume_mm3
    out["volume_m3"] = volume_m3
    out["mass_kg"] = mass_kg

    return out


def generate_candidates(
    type_row: pd.Series,
    constraints: Dict[str, int],
) -> pd.DataFrame:

    l_value = int(type_row["l"])

    if "l" in constraints and int(constraints["l"]) != l_value:
        return pd.DataFrame()


    if "n" in constraints:
        n_fixed = int(constraints["n"])
        if not (int(type_row["n_min"]) <= n_fixed <= int(type_row["n_max"])):
            return pd.DataFrame()
        n_values = np.array([n_fixed], dtype=int)
    else:
        n_values = np.arange(
            int(type_row["n_min"]),
            int(type_row["n_max"]) + 1,
            N_STEP,
            dtype=int,
        )


    if "t" in constraints:
        t_fixed = int(constraints["t"])
        if not (int(type_row["t_min"]) <= t_fixed <= int(type_row["t_max"])):
            return pd.DataFrame()
        t_values = np.array([t_fixed], dtype=int)
    else:
        t_values = np.arange(
            int(type_row["t_min"]),
            int(type_row["t_max"]) + 1,
            T_STEP,
            dtype=int,
        )


    if "h" in constraints:
        h_fixed = int(constraints["h"])


        if h_fixed % H_STEP != 0:
            return pd.DataFrame()

        if not (int(type_row["h_min"]) <= h_fixed <= int(type_row["h_max"])):
            return pd.DataFrame()

        h_values = np.array([h_fixed], dtype=int)
    else:
        h_values = np.arange(
            int(type_row["h_min"]),
            int(type_row["h_max"]) + 1,
            H_STEP,
            dtype=int,
        )

    nn, tt, hh = np.meshgrid(
        n_values,
        t_values,
        h_values,
        indexing="ij",
    )

    count = nn.size

    candidates = pd.DataFrame({
        "l": np.full(count, l_value, dtype=int),
        "b": np.full(count, float(type_row["b"])),
        "d": np.full(count, float(type_row["d"])),
        "hr": np.full(count, float(type_row["hr"])),
        "n": nn.ravel().astype(int),
        "t": tt.ravel().astype(int),
        "h": hh.ravel().astype(int),
    })

    return add_material_usage(candidates)


def predict_candidates(
    model: Any,
    feature_cols: List[str],
    candidates: pd.DataFrame,
    target_ksF: float,
    tolerance_percent: float,
) -> pd.DataFrame:

    missing = [c for c in feature_cols if c not in candidates.columns]
    if missing:
        raise ValueError(
            f"The loaded model expects features {feature_cols}, but the "
            f"candidate table is missing: {missing}"
        )

    X = candidates[feature_cols].copy()

    pred = np.asarray(model.predict(X), dtype=float).reshape(-1)

    if len(pred) != len(candidates):
        raise RuntimeError(
            "Model prediction length does not match candidate count."
        )

    out = candidates.copy()
    out["target_ksF"] = float(target_ksF)
    out["predicted_ksF"] = pred
    out["abs_error"] = np.abs(pred - target_ksF)
    out["relative_error_percent"] = (
        out["abs_error"] / max(abs(target_ksF), 1e-12) * 100.0
    )
    out["within_tolerance"] = (
        out["relative_error_percent"] <= float(tolerance_percent)
    )

    return out


def pareto_front(feasible: pd.DataFrame) -> pd.DataFrame:
    if feasible.empty:
        return feasible.copy()

    tmp = feasible.sort_values(
        ["mass_kg", "relative_error_percent"],
        ascending=[True, True],
    ).reset_index(drop=True)

    keep = []
    best_error = np.inf

    for i, row in tmp.iterrows():
        err = float(row["relative_error_percent"])

        if err < best_error - 1e-12:
            keep.append(i)
            best_error = err

    return tmp.loc[keep].reset_index(drop=True)


def diverse_material_top(
    feasible: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    if feasible.empty:
        return feasible.copy()

    return (
        feasible.sort_values(
            ["mass_kg", "relative_error_percent"],
            ascending=[True, True],
        )
        .drop_duplicates(subset=["l", "n", "t"], keep="first")
        .head(top_n)
        .reset_index(drop=True)
    )


def run_recommendation(
    model: Any,
    feature_cols: List[str],
    type_table: pd.DataFrame,
    target_ksF: float,
    tolerance_percent: float,
    constraints: Dict[str, int],
) -> Dict[str, pd.DataFrame]:

    parts = []

    for _, type_row in type_table.iterrows():
        cand = generate_candidates(type_row, constraints)

        if cand.empty:
            continue

        pred = predict_candidates(
            model=model,
            feature_cols=feature_cols,
            candidates=cand,
            target_ksF=target_ksF,
            tolerance_percent=tolerance_percent,
        )
        parts.append(pred)

    if not parts:
        raise ValueError(
            "No candidate combination satisfies the specified fixed parameters "
            "inside the database ranges."
        )

    all_df = pd.concat(parts, ignore_index=True)

    feasible = all_df[
        all_df["within_tolerance"]
    ].copy()


    global_material = diverse_material_top(
        feasible,
        GLOBAL_TOP_N,
    )


    per_type_parts = []
    for _, type_row in type_table.iterrows():
        l_value = int(type_row["l"])
        g = feasible[feasible["l"] == l_value]

        if g.empty:
            continue

        per_type_parts.append(
            diverse_material_top(g, PER_TYPE_TOP_N)
        )

    per_type_top = (
        pd.concat(per_type_parts, ignore_index=True)
        if per_type_parts
        else pd.DataFrame(columns=all_df.columns)
    )


    best_each_type_parts = []

    for _, type_row in type_table.iterrows():
        l_value = int(type_row["l"])

        if "l" in constraints and int(constraints["l"]) != l_value:
            continue

        g_all = all_df[all_df["l"] == l_value]
        if g_all.empty:
            continue

        g_feas = g_all[g_all["within_tolerance"]]

        if not g_feas.empty:
            best = (
                g_feas.sort_values(
                    ["mass_kg", "relative_error_percent"],
                    ascending=[True, True],
                )
                .iloc[[0]]
                .copy()
            )
            best["selection_basis"] = (
                f"minimum mass within ±{tolerance_percent:g}%"
            )
        else:
            best = (
                g_all.sort_values(
                    ["relative_error_percent", "mass_kg"],
                    ascending=[True, True],
                )
                .iloc[[0]]
                .copy()
            )
            best["selection_basis"] = (
                "minimum error; no solution within tolerance"
            )

        best_each_type_parts.append(best)

    best_each_type = (
        pd.concat(best_each_type_parts, ignore_index=True)
        if best_each_type_parts
        else pd.DataFrame(columns=all_df.columns)
    )


    minimum_error = (
        all_df.sort_values(
            ["relative_error_percent", "mass_kg"],
            ascending=[True, True],
        )
        .drop_duplicates(subset=["l", "n", "t"], keep="first")
        .head(GLOBAL_TOP_N)
        .reset_index(drop=True)
    )


    pareto = pareto_front(feasible)

    if len(pareto) > GLOBAL_TOP_N:

        idx = np.unique(
            np.linspace(
                0,
                len(pareto) - 1,
                GLOBAL_TOP_N,
            ).round().astype(int)
        )
        pareto_show = pareto.iloc[idx].reset_index(drop=True)
    else:
        pareto_show = pareto.copy()

    return {
        "all_candidates": all_df,
        "feasible": feasible,
        "global_material_top": global_material,
        "per_type_top": per_type_top,
        "best_each_type": best_each_type,
        "minimum_error_top": minimum_error,
        "pareto_top": pareto_show,
    }


class RecommendationWorker(QThread):

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        model: Any,
        feature_cols: List[str],
        type_table: pd.DataFrame,
        target_ksF: float,
        tolerance_percent: float,
        constraints: Dict[str, int],
    ):
        super().__init__()

        self.model = model
        self.feature_cols = feature_cols
        self.type_table = type_table
        self.target_ksF = target_ksF
        self.tolerance_percent = tolerance_percent
        self.constraints = constraints

    def run(self):
        try:
            result = run_recommendation(
                model=self.model,
                feature_cols=self.feature_cols,
                type_table=self.type_table,
                target_ksF=self.target_ksF,
                tolerance_percent=self.tolerance_percent,
                constraints=self.constraints,
            )
            self.finished_ok.emit(result)

        except Exception:
            self.failed.emit(traceback.format_exc())


class RichTextHeaderView(QHeaderView):

    def paintSection(self, painter, rect, logicalIndex):
        if not rect.isValid():
            return

        opt = QStyleOptionHeader()
        self.initStyleOption(opt)
        opt.rect = rect
        opt.section = logicalIndex
        opt.text = ""

        self.style().drawControl(QStyle.CE_Header, opt, painter, self)

        value = self.model().headerData(
            logicalIndex,
            self.orientation(),
            Qt.DisplayRole,
        )
        html = "" if value is None else str(value)

        doc = QTextDocument()
        doc.setDefaultFont(self.font())
        doc.setDocumentMargin(0)
        doc.setHtml(
            '<div style="text-align:center; color:#223646;">'
            + html
            + "</div>"
        )

        text_rect = self.style().subElementRect(
            QStyle.SE_HeaderLabel,
            opt,
            self,
        )

        painter.save()
        painter.translate(text_rect.topLeft())
        doc.setTextWidth(text_rect.width())

        y_offset = max(
            0.0,
            (text_rect.height() - doc.size().height()) / 2.0,
        )
        painter.translate(0, y_offset)

        ctx = QAbstractTextDocumentLayout.PaintContext()
        doc.documentLayout().draw(painter, ctx)
        painter.restore()


class AspectRatioPixmapLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._source_pixmap = QPixmap()
        self.setAlignment(Qt.AlignCenter)

    def set_source_pixmap(self, pixmap: QPixmap) -> None:
        self._source_pixmap = pixmap
        self._refresh_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_pixmap()

    def _refresh_pixmap(self) -> None:
        if self._source_pixmap.isNull():
            return
        self.setPixmap(
            self._source_pixmap.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        )


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.model: Any = None
        self.model_feature_cols: List[str] = DEFAULT_FEATURE_COLS.copy()
        self.df: Optional[pd.DataFrame] = None
        self.type_table: Optional[pd.DataFrame] = None

        self.worker: Optional[RecommendationWorker] = None
        self.last_result: Optional[Dict[str, pd.DataFrame]] = None
        self.last_target_ksFsF: Optional[float] = None
        self.last_constraints: Dict[str, int] = {}

        self.setWindowTitle("CSP Axial Stiffness Designer")
        self.resize(1640, 960)
        self.setMinimumSize(1420, 840)

        self._build_ui()
        self._apply_style()
        self._load_project()


    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(30, 18, 30, 26)
        root.setSpacing(16)

        header = QFrame()
        header.setObjectName("headerFrame")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(18, 8, 18, 8)
        header_layout.setSpacing(7)

        title = QLabel("Parameter Recommendation for Axial Stiffness of Corrugated Steel Plates")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(title)

        accent_line = QFrame()
        accent_line.setObjectName("accentLine")
        accent_line.setFixedHeight(4)
        accent_line.setFixedWidth(150)
        header_layout.addWidget(accent_line, 0, Qt.AlignHCenter)

        root.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(22)
        root.addLayout(body, 1)


        left = QFrame()
        left.setObjectName("panel")
        left.setFixedWidth(455)

        lv = QVBoxLayout(left)
        lv.setContentsMargins(24, 22, 24, 22)
        lv.setSpacing(12)

        target_group = QGroupBox("Target axial stiffness")
        target_group.setObjectName("inputGroup")
        target_form = QFormLayout(target_group)
        target_form.setVerticalSpacing(10)
        target_form.setHorizontalSpacing(16)

        self.target_spin = QDoubleSpinBox()
        self.target_spin.setRange(0.001, 1e9)
        self.target_spin.setDecimals(3)
        self.target_spin.setValue(1000.0)
        self.target_spin.setSingleStep(100.0)

        self.tolerance_spin = QDoubleSpinBox()
        self.tolerance_spin.setRange(0.1, 20.0)
        self.tolerance_spin.setDecimals(1)
        self.tolerance_spin.setValue(DEFAULT_TOLERANCE_PERCENT)
        self.tolerance_spin.setSuffix(" %")

        target_ksFsF_label = QLabel(f"Target {KSF_HTML}")
        target_ksFsF_label.setObjectName("inputLabel")

        tolerance_label = QLabel("Tolerance")
        tolerance_label.setObjectName("inputLabel")

        target_form.addRow(target_ksFsF_label, self.target_spin)
        target_form.addRow(tolerance_label, self.tolerance_spin)
        lv.addWidget(target_group)

        const_group = QGroupBox("Parameter constraints")
        const_group.setObjectName("inputGroup")
        cg = QGridLayout(const_group)
        cg.setContentsMargins(12, 10, 12, 10)
        cg.setHorizontalSpacing(10)
        cg.setVerticalSpacing(8)
        cg.setColumnMinimumWidth(0, 72)
        cg.setColumnStretch(1, 1)

        self.fix_l = QCheckBox("l")
        self.l_combo = QComboBox()
        self.l_combo.setEnabled(False)
        self.fix_l.toggled.connect(self._fixed_l_changed)
        self.l_combo.currentIndexChanged.connect(self._fixed_l_changed)
        cg.addWidget(self.fix_l, 0, 0)
        cg.addWidget(self.l_combo, 0, 1)

        self.fix_n = QCheckBox("n")
        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 9999)
        self.n_spin.setValue(7)
        self.n_spin.setEnabled(False)
        self.fix_n.toggled.connect(self.n_spin.setEnabled)
        cg.addWidget(self.fix_n, 1, 0)
        cg.addWidget(self.n_spin, 1, 1)

        self.fix_t = QCheckBox("t")
        self.t_spin = QSpinBox()
        self.t_spin.setRange(1, 9999)
        self.t_spin.setValue(16)
        self.t_spin.setEnabled(False)
        self.fix_t.toggled.connect(self.t_spin.setEnabled)
        cg.addWidget(self.fix_t, 2, 0)
        cg.addWidget(self.t_spin, 2, 1)

        self.fix_h = QCheckBox("h")
        self.h_spin = QSpinBox()
        self.h_spin.setRange(50, 100000)
        self.h_spin.setSingleStep(H_STEP)
        self.h_spin.setValue(1000)
        self.h_spin.setEnabled(False)
        self.fix_h.toggled.connect(self.h_spin.setEnabled)
        cg.addWidget(self.fix_h, 3, 0)
        cg.addWidget(self.h_spin, 3, 1)

        lv.addWidget(const_group)

        self.run_btn = QPushButton("Recommend")
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.clicked.connect(self.run_recommendation)
        lv.addWidget(self.run_btn)

        action_row = QHBoxLayout()
        action_row.setSpacing(12)

        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self.reset_inputs)

        self.export_btn = QPushButton("Export")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_results)

        action_row.addWidget(reset_btn)
        action_row.addWidget(self.export_btn)
        lv.addLayout(action_row)

        definition_group = QGroupBox("Parameter definitions")
        definition_group.setObjectName("definitionGroup")
        definition_layout = QGridLayout(definition_group)
        definition_layout.setContentsMargins(12, 10, 12, 10)
        definition_layout.setHorizontalSpacing(6)
        definition_layout.setVerticalSpacing(7)


        definition_layout.setColumnMinimumWidth(0, 26)
        definition_layout.setColumnStretch(0, 0)
        definition_layout.setColumnStretch(1, 1)

        parameter_definitions = [
            (KSF_HTML, "Axial stiffness of corrugated steel plates (N/mm)"),
            ("l", "Corrugation type"),
            ("n", "Number of corrugations"),
            ("t", "Plate thickness (mm)"),
            ("h", "Plate height (mm)"),
        ]

        for row, (symbol, meaning) in enumerate(parameter_definitions):
            symbol_label = QLabel(symbol)
            symbol_label.setObjectName("definitionSymbol")
            symbol_label.setFixedWidth(26)
            symbol_label.setAlignment(Qt.AlignCenter)

            meaning_label = QLabel(meaning)
            meaning_label.setObjectName("definitionText")
            meaning_label.setWordWrap(True)

            definition_layout.addWidget(symbol_label, row, 0)
            definition_layout.addWidget(meaning_label, row, 1)

        lv.addWidget(definition_group)

        self.status_label = QLabel("Loading")
        self.status_label.setObjectName("status")
        self.status_label.setAlignment(Qt.AlignCenter)
        lv.addWidget(self.status_label)
        lv.addStretch()

        body.addWidget(left)


        right = QFrame()
        right.setObjectName("panel")

        rv = QVBoxLayout(right)
        rv.setContentsMargins(22, 20, 22, 22)
        rv.setSpacing(13)

        schematic_frame = QFrame()
        schematic_frame.setObjectName("schematicFrame")
        schematic_layout = QVBoxLayout(schematic_frame)
        schematic_layout.setContentsMargins(10, 4, 10, 4)

        self.schematic_label = AspectRatioPixmapLabel()
        self.schematic_label.setMinimumHeight(205)
        self.schematic_label.setMaximumHeight(235)

        self._load_schematic_image()

        schematic_layout.addWidget(self.schematic_label)
        rv.addWidget(schematic_frame)

        summary_group = QGroupBox("Recommended design")
        summary_group.setObjectName("resultGroup")
        sg = QGridLayout(summary_group)
        sg.setContentsMargins(12, 15, 12, 12)
        sg.setHorizontalSpacing(8)
        sg.setVerticalSpacing(8)

        summary_min_widths = [78, 58, 96, 112, 150, 105, 140, 140]
        for col, width in enumerate(summary_min_widths):
            sg.setColumnMinimumWidth(col, width)
            sg.setColumnStretch(col, 1)

        summary_defs = [
            ("Type l", "l"),
            ("n", "n"),
            ("t", "t"),
            ("h", "h"),
            (f"Predicted {KSF_HTML}", "predicted_ksF"),
            ("Error", "relative_error_percent"),
            ("Volume", "volume_m3"),
            ("Mass", "mass_kg"),
        ]

        self.summary_labels = {}
        for col, (name, key) in enumerate(summary_defs):
            card = QFrame()
            if key == "mass_kg":
                card.setObjectName("summaryCardAccent")
            elif key == "predicted_ksF":
                card.setObjectName("summaryCardPrimary")
            else:
                card.setObjectName("summaryCard")

            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(8, 12, 8, 12)
            card_layout.setSpacing(4)

            label = QLabel(name)
            label.setObjectName("summaryName")
            label.setAlignment(Qt.AlignCenter)

            value = QLabel("-")
            if key == "mass_kg":
                value.setObjectName("summaryValueAccent")
            elif key == "predicted_ksF":
                value.setObjectName("summaryValuePrimary")
            else:
                value.setObjectName("summaryValue")
            value.setAlignment(Qt.AlignCenter)
            value.setWordWrap(False)

            card_layout.addWidget(label)
            card_layout.addWidget(value)
            sg.addWidget(card, 0, col)
            self.summary_labels[key] = value

        rv.addWidget(summary_group)

        self.tabs = QTabWidget()
        self.tables = {}

        for tab_name, key in [
            ("Minimum material", "global_material_top"),
            ("By type", "best_each_type"),
            ("Minimum error", "minimum_error_top"),
            ("Pareto", "pareto_top"),
        ]:
            table = QTableWidget()
            table.setEditTriggers(QTableWidget.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectRows)
            table.setAlternatingRowColors(True)
            table.verticalHeader().setVisible(False)
            table.verticalHeader().setDefaultSectionSize(46)
            rich_header = RichTextHeaderView(Qt.Horizontal, table)
            table.setHorizontalHeader(rich_header)
            table.horizontalHeader().setMinimumHeight(50)
            table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            self.tabs.addTab(table, tab_name)
            self.tables[key] = table

        rv.addWidget(self.tabs, 1)
        body.addWidget(right, 1)

        self._add_shadow(left)
        self._add_shadow(right)

    def _add_shadow(self, widget):
        shadow = QGraphicsDropShadowEffect(widget)
        shadow.setBlurRadius(30)
        shadow.setOffset(0, 5)
        shadow.setColor(QColor(25, 50, 70, 28))
        widget.setGraphicsEffect(shadow)


    def _apply_style(self):
        self.setFont(QFont("Arial", 13))

        self.setStyleSheet(f"""
        QMainWindow {{
            background: {LIGHT_BG};
        }}

        QFrame#headerFrame {{
            background: transparent;
            border: none;
        }}

        QLabel#title {{
            font-family: Arial;
            font-size: 34px;
            font-weight: 700;
            color: {DARK};
            padding: 3px 0 0 0;
        }}

        QFrame#accentLine {{
            background: qlineargradient(
                x1:0, y1:0, x2:1, y2:0,
                stop:0 {BLUE_DARK},
                stop:0.62 {BLUE},
                stop:1 {ORANGE}
            );
            border: none;
            border-radius: 2px;
        }}

        QFrame#panel {{
            background: {WHITE};
            border: 1px solid #CBD8E1;
            border-radius: 14px;
        }}

        QFrame#schematicFrame {{
            background: #FBFCFD;
            border: 1px solid #DCE6EC;
            border-radius: 10px;
        }}

        QGroupBox {{
            background: {WHITE};
            border: 1px solid #D5E0E7;
            border-radius: 10px;
            margin-top: 15px;
            padding-top: 12px;
            font-family: Arial;
            font-size: 20px;
            font-weight: 700;
            color: {DARK};
        }}

        QGroupBox::title {{
            subcontrol-origin: margin;
            left: 14px;
            padding: 0 8px;
            background: {WHITE};
            color: {DARK};
        }}

        QGroupBox#inputGroup {{
            border: 1px solid #D4E0E8;
        }}

        QGroupBox#definitionGroup {{
            background: #FAFCFD;
            border: 1px solid #DCE6EC;
        }}

        QGroupBox#definitionGroup::title {{
            background: #FAFCFD;
        }}

        QGroupBox#resultGroup {{
            border: 1px solid #CFDDE6;
        }}

        QLabel {{
            font-family: Arial;
            font-size: 16px;
            color: {DARK};
        }}

        QLabel#inputLabel {{
            font-family: Arial;
            font-size: 18px;
            font-weight: 500;
            color: {DARK};
        }}

        QLabel#definitionSymbol {{
            font-family: Arial;
            font-size: 18px;
            font-style: italic;
            font-weight: 700;
            color: {BLUE_DARK};
            min-width: 26px;
        }}

        QLabel#definitionText {{
            font-family: Arial;
            font-size: 14px;
            color: {GRAY};
        }}

        QSpinBox,
        QDoubleSpinBox,
        QComboBox {{
            min-height: 46px;
            border: 1px solid #AFC0CC;
            border-radius: 8px;
            background: #FBFCFD;
            padding: 0 11px;
            font-family: Arial;
            font-size: 17px;
            color: {DARK};
            selection-background-color: {BLUE};
        }}

        QSpinBox:hover,
        QDoubleSpinBox:hover,
        QComboBox:hover {{
            border: 1px solid #7EAEC9;
            background: {WHITE};
        }}

        QSpinBox:focus,
        QDoubleSpinBox:focus,
        QComboBox:focus {{
            border: 2px solid {BLUE};
            background: {WHITE};
        }}

        QComboBox:disabled,
        QSpinBox:disabled,
        QDoubleSpinBox:disabled {{
            background: #F3F6F8;
            color: #A0ABB3;
            border: 1px solid #D6DEE4;
        }}

        QCheckBox {{
            font-family: Arial;
            font-size: 20px;
            font-style: italic;
            color: {DARK};
            spacing: 11px;
        }}

        QCheckBox::indicator {{
            width: 19px;
            height: 19px;
        }}

        QPushButton {{
            min-height: 48px;
            border: 1px solid #A9BAC5;
            border-radius: 8px;
            background: #FBFCFD;
            color: {DARK};
            font-family: Arial;
            font-size: 15px;
            font-weight: 500;
            padding: 0 16px;
        }}

        QPushButton:hover {{
            background: #F0F6F9;
            border: 1px solid #83AFC8;
        }}

        QPushButton:pressed {{
            background: #E5F0F6;
        }}

        QPushButton#primaryButton {{
            min-height: 58px;
            background: qlineargradient(
                x1:0, y1:0, x2:1, y2:0,
                stop:0 {BLUE_DARK},
                stop:1 {BLUE}
            );
            border: none;
            border-radius: 9px;
            color: {WHITE};
            font-family: Arial;
            font-size: 18px;
            font-weight: 700;
        }}

        QPushButton#primaryButton:hover {{
            background: qlineargradient(
                x1:0, y1:0, x2:1, y2:0,
                stop:0 #2F7199,
                stop:1 #468FBB
            );
        }}

        QPushButton#primaryButton:pressed {{
            background: {BLUE_DARK};
        }}

        QPushButton:disabled {{
            background: #E8EDF0;
            color: #9EA8AF;
            border-color: #D9E0E4;
        }}

        QLabel#status {{
            color: {BLUE_DARK};
            background: {BLUE_SOFT};
            border: 1px solid #D2E6F1;
            border-radius: 7px;
            padding: 9px;
            font-size: 14px;
            font-weight: 600;
        }}

        QFrame#summaryCard {{
            background: #F8FAFB;
            border: 1px solid #DCE5EB;
            border-radius: 9px;
        }}

        QFrame#summaryCardPrimary {{
            background: {BLUE_SOFT};
            border: 1px solid #A9D2E8;
            border-radius: 9px;
        }}

        QFrame#summaryCardAccent {{
            background: {ORANGE_SOFT};
            border: 1px solid #F0C29A;
            border-radius: 9px;
        }}

        QLabel#summaryName {{
            color: {GRAY};
            font-size: 17px;
            font-weight: 500;
        }}

        QLabel#summaryValue {{
            color: {DARK};
            font-size: 21px;
            font-weight: 700;
        }}

        QLabel#summaryValuePrimary {{
            color: {BLUE_DARK};
            font-size: 22px;
            font-weight: 700;
        }}

        QLabel#summaryValueAccent {{
            color: {ORANGE};
            font-size: 22px;
            font-weight: 700;
        }}

        QTabWidget::pane {{
            border: 1px solid #CFDAE1;
            background: {WHITE};
            top: -1px;
        }}

        QTabBar::tab {{
            background: #EAF0F4;
            color: #596A76;
            padding: 12px 25px;
            border: 1px solid #D4DEE5;
            border-bottom: none;
            min-width: 112px;
            font-family: Arial;
            font-size: 15px;
            font-weight: 500;
        }}

        QTabBar::tab:hover {{
            background: #F2F7FA;
            color: {BLUE_DARK};
        }}

        QTabBar::tab:selected {{
            background: {WHITE};
            color: {BLUE_DARK};
            font-weight: 700;
            border-top: 3px solid {BLUE};
            padding-top: 10px;
        }}

        QTableWidget {{
            gridline-color: #E1E7EB;
            alternate-background-color: #F8FAFB;
            background: {WHITE};
            color: {DARK};
            font-family: Arial;
            font-size: 14px;
            border: none;
            selection-background-color: #DDEEF7;
            selection-color: {DARK};
        }}

        QTableWidget::item {{
            padding: 8px 6px;
        }}

        QHeaderView::section {{
            background: {TABLE_HEAD};
            color: {DARK};
            border: none;
            border-right: 1px solid #D4DEE5;
            border-bottom: 1px solid #CBD7DF;
            padding: 10px 8px;
            font-family: Arial;
            font-size: 15px;
            font-weight: 700;
        }}

        QScrollBar:vertical {{
            background: #F3F6F8;
            width: 11px;
            margin: 2px;
            border: none;
        }}

        QScrollBar::handle:vertical {{
            background: #BCC9D2;
            min-height: 32px;
            border-radius: 5px;
        }}

        QScrollBar::handle:vertical:hover {{
            background: #99ACB9;
        }}

        QScrollBar::add-line:vertical,
        QScrollBar::sub-line:vertical {{
            height: 0px;
        }}

        QScrollBar:horizontal {{
            background: #F3F6F8;
            height: 11px;
            margin: 2px;
            border: none;
        }}

        QScrollBar::handle:horizontal {{
            background: #BCC9D2;
            min-width: 32px;
            border-radius: 5px;
        }}

        QScrollBar::add-line:horizontal,
        QScrollBar::sub-line:horizontal {{
            width: 0px;
        }}
        """)

    def _load_schematic_image(self):
        image_path = Path(IMAGE_PATH)


        if not image_path.is_absolute():
            image_path = (SCRIPT_DIR / image_path).resolve()

        if not image_path.exists():
            self.schematic_label.setText(
                "Image not found\n" + str(image_path)
            )
            self.schematic_label.setStyleSheet(
                "color: #7A8791; font-size: 14px;"
            )
            return

        pixmap = QPixmap(str(image_path))

        if pixmap.isNull():
            self.schematic_label.setText(
                "Image load failed\n" + str(image_path)
            )
            self.schematic_label.setStyleSheet(
                "color: #7A8791; font-size: 14px;"
            )
            return

        self.schematic_label.setText("")
        self.schematic_label.setStyleSheet("")
        self.schematic_label.set_source_pixmap(pixmap)


    def _load_project(self):
        try:
            self.model = load_model_file(MODEL_PATH)
            self.model_feature_cols = infer_model_feature_cols(self.model)

            self.df = read_database(DATA_PATH)
            self.type_table = build_type_table(self.df)
            self._populate_type_controls()

            supported = {"l", "b", "d", "hr", "n", "t", "h"}
            unsupported = [
                c for c in self.model_feature_cols
                if c not in supported
            ]
            if unsupported:
                raise ValueError(
                    f"Unsupported model inputs: {unsupported}"
                )

            self.status_label.setText("Ready")

        except Exception as e:
            self.model = None
            self.df = None
            self.type_table = None
            self.status_label.setText("Load failed")
            QMessageBox.critical(
                self,
                "Load failed",
                f"{e}\n\n"
                f"MODEL_PATH:\n{MODEL_PATH}\n\n"
                f"DATA_PATH:\n{DATA_PATH}",
            )


    def _populate_type_controls(self):
        if self.type_table is None:
            return

        self.l_combo.clear()
        for l_value in self.type_table["l"]:
            self.l_combo.addItem(str(int(l_value)), int(l_value))

        self.n_spin.setRange(
            int(self.type_table["n_min"].min()),
            int(self.type_table["n_max"].max()),
        )
        self.t_spin.setRange(
            int(self.type_table["t_min"].min()),
            int(self.type_table["t_max"].max()),
        )
        self.h_spin.setRange(
            int(self.type_table["h_min"].min()),
            int(self.type_table["h_max"].max()),
        )
        self.h_spin.setSingleStep(H_STEP)
        self._fixed_l_changed()

    def _fixed_l_changed(self):
        enabled = self.fix_l.isChecked()
        self.l_combo.setEnabled(enabled)

        if (
            not enabled
            or self.type_table is None
            or self.l_combo.count() == 0
        ):
            if self.type_table is not None:
                self.n_spin.setRange(
                    int(self.type_table["n_min"].min()),
                    int(self.type_table["n_max"].max()),
                )
                self.t_spin.setRange(
                    int(self.type_table["t_min"].min()),
                    int(self.type_table["t_max"].max()),
                )
                self.h_spin.setRange(
                    int(self.type_table["h_min"].min()),
                    int(self.type_table["h_max"].max()),
                )
            return

        l_value = int(self.l_combo.currentData())
        match = self.type_table[self.type_table["l"] == l_value]
        if match.empty:
            return

        row = match.iloc[0]
        self.n_spin.setRange(int(row["n_min"]), int(row["n_max"]))
        self.t_spin.setRange(int(row["t_min"]), int(row["t_max"]))
        self.h_spin.setRange(int(row["h_min"]), int(row["h_max"]))

    def _get_constraints(self) -> Dict[str, int]:
        constraints: Dict[str, int] = {}

        if self.fix_l.isChecked():
            constraints["l"] = int(self.l_combo.currentData())
        if self.fix_n.isChecked():
            constraints["n"] = int(self.n_spin.value())
        if self.fix_t.isChecked():
            constraints["t"] = int(self.t_spin.value())
        if self.fix_h.isChecked():
            h = int(self.h_spin.value())
            constraints["h"] = int(round(h / H_STEP) * H_STEP)

        return constraints

    def reset_inputs(self):
        self.target_spin.setValue(1000.0)
        self.tolerance_spin.setValue(DEFAULT_TOLERANCE_PERCENT)

        self.fix_l.setChecked(False)
        self.fix_n.setChecked(False)
        self.fix_t.setChecked(False)
        self.fix_h.setChecked(False)
        self._fixed_l_changed()

        for lab in self.summary_labels.values():
            lab.setText("-")

        for table in self.tables.values():
            table.clear()
            table.setRowCount(0)
            table.setColumnCount(0)

        self.last_result = None
        self.export_btn.setEnabled(False)
        self.status_label.setText("Ready" if self.model is not None else "Load failed")


    def run_recommendation(self):
        if self.model is None or self.type_table is None:
            QMessageBox.warning(
                self,
                "Not ready",
                "Model or database is not loaded.",
            )
            return

        target_ksF = float(self.target_spin.value())
        tolerance = float(self.tolerance_spin.value())
        constraints = self._get_constraints()

        self.run_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.status_label.setText("Searching...")

        self.worker = RecommendationWorker(
            model=self.model,
            feature_cols=self.model_feature_cols,
            type_table=self.type_table,
            target_ksF=target_ksF,
            tolerance_percent=tolerance,
            constraints=constraints,
        )
        self.worker.finished_ok.connect(
            lambda result: self._recommendation_finished(
                result,
                target_ksF,
                constraints,
            )
        )
        self.worker.failed.connect(self._recommendation_failed)
        self.worker.start()

    def _recommendation_finished(
        self,
        result: Dict[str, pd.DataFrame],
        target_ksF: float,
        constraints: Dict[str, int],
    ):
        self.run_btn.setEnabled(True)
        self.export_btn.setEnabled(True)

        self.last_result = result
        self.last_target_ksFsF = target_ksF
        self.last_constraints = constraints

        for key, table in self.tables.items():
            self._fill_table(table, result.get(key, pd.DataFrame()))

        best = result.get("global_material_top", pd.DataFrame())

        if not best.empty:
            self._update_summary(best.iloc[0])
            self.status_label.setText("Completed")
        else:
            minimum = result.get("minimum_error_top", pd.DataFrame())
            if not minimum.empty:
                self._update_summary(minimum.iloc[0])
            self.status_label.setText("No feasible design")

    def _recommendation_failed(self, error_text: str):
        self.run_btn.setEnabled(True)
        self.export_btn.setEnabled(False)
        self.status_label.setText("Failed")
        QMessageBox.critical(self, "Recommendation failed", error_text)


    def _update_summary(self, row: pd.Series):
        values = {
            "l": str(int(row["l"])),
            "n": str(int(row["n"])),
            "t": f"{int(row['t'])} mm",
            "h": f"{int(row['h'])} mm",
            "predicted_ksF": f"{float(row['predicted_ksF']):.2f} N/mm",
            "relative_error_percent": f"{float(row['relative_error_percent']):.2f}%",
            "volume_m3": f"{float(row['volume_m3']):.4f} m³",
            "mass_kg": f"{float(row['mass_kg']):.2f} kg",
        }

        for key, value in values.items():
            self.summary_labels[key].setText(value)

    def _fill_table(self, table: QTableWidget, df: pd.DataFrame):
        if df is None or df.empty:
            table.clear()
            table.setRowCount(0)
            table.setColumnCount(0)
            return

        columns = [
            "l", "n", "t", "h",
            "predicted_ksF",
            "relative_error_percent",
            "volume_m3",
            "mass_kg",
        ]
        columns = [c for c in columns if c in df.columns]

        headers = {
            "l": "l",
            "n": "n",
            "t": "t (mm)",
            "h": "h (mm)",
            "predicted_ksF": f"Predicted {KSF_HTML} (N/mm)",
            "relative_error_percent": "Error (%)",
            "volume_m3": "Volume (m³)",
            "mass_kg": "Mass (kg)",
        }

        table.setColumnCount(len(columns))
        table.setRowCount(len(df))
        table.setHorizontalHeaderLabels([headers[c] for c in columns])

        for row_idx, (_, row) in enumerate(df.iterrows()):
            for col_idx, col in enumerate(columns):
                value = row[col]

                if col in {"l", "n", "t", "h"}:
                    txt = str(int(value))
                elif col == "predicted_ksF":
                    txt = f"{float(value):.3f}"
                elif col == "relative_error_percent":
                    txt = f"{float(value):.4f}"
                elif col == "volume_m3":
                    txt = f"{float(value):.6f}"
                elif col == "mass_kg":
                    txt = f"{float(value):.3f}"
                else:
                    txt = str(value)

                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignCenter)

                if row_idx == 0:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    item.setBackground(QColor("#EAF4FB"))

                table.setItem(row_idx, col_idx, item)

        table.resizeRowsToContents()


    def _export_gui_png(self, file_path: Path, scale: float = 3.0):
        widget = self.centralWidget()

        pixmap = QPixmap(
            int(widget.width() * scale),
            int(widget.height() * scale),
        )


        pixmap.setDevicePixelRatio(scale)
        pixmap.fill(QColor("#FFFFFF"))

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        widget.render(
            painter,
            QPoint(0, 0),
        )

        painter.end()

        if not pixmap.save(str(file_path), "PNG"):
            raise RuntimeError("Failed to export GUI image.")

    def export_results(self):
        if self.last_result is None:
            return

        default_name = f"recommend_ksF_{self.last_target_ksFsF:g}.xlsx"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export results",
            str(SCRIPT_DIR / default_name),
            "Excel Workbook (*.xlsx)",
        )
        if not file_path:
            return

        try:
            out = Path(file_path)

            with pd.ExcelWriter(out, engine="openpyxl") as writer:
                if self.type_table is not None:
                    self.type_table.to_excel(
                        writer,
                        sheet_name="type_geometry_ranges",
                        index=False,
                    )

                sheet_map = {
                    "best_each_type": "best_each_type",
                    "global_material_top": "global_material_top",
                    "per_type_top": "per_type_top",
                    "minimum_error_top": "minimum_error_top",
                    "pareto_top": "pareto_top",
                    "feasible": "all_feasible",
                }

                for key, sheet in sheet_map.items():
                    df = self.last_result.get(key)
                    if df is not None:
                        df.to_excel(writer, sheet_name=sheet, index=False)


            gui_path = out.with_name(out.stem + "_GUI.png")
            self._export_gui_png(gui_path, scale=3.0)

            self.status_label.setText("Exported")

        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))


def main():

    app = QApplication(sys.argv)
    app.setFont(
        QFont("Arial", 13)
    )

    window = MainWindow()
    window.show()

    sys.exit(
        app.exec()
    )


if __name__ == "__main__":
    main()
