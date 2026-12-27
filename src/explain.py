import joblib
import shap
import matplotlib.pyplot as plt
import pandas as pd
from src.config import MODEL_PATH, FIGURES_DIR
from src.data import load_data
from src.config import FEATURES, TARGET

def main() -> None:
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    X = load_data()[FEATURES]
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    sample = X.sample(min(250, len(X)), random_state=42)
    transformed = preprocessor.transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = preprocessor.get_feature_names_out()
    # TreeExplainer is suitable for tree ensembles; use a model-agnostic explainer otherwise.
    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(transformed)
        if isinstance(values, list):
            values = values[-1]
        if getattr(values, "ndim", 0) == 3:
            values = values[:, :, -1]
    else:
        background = shap.sample(transformed, min(50, transformed.shape[0]))
        explainer = shap.Explainer(model.predict_proba, background)
        values = explainer(transformed).values
        if values.ndim == 3:
            values = values[:, :, 1]
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(values, transformed, feature_names=names, show=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()
    importance = pd.DataFrame({"feature": names, "mean_abs_shap": abs(values).mean(axis=0)})
    importance.sort_values("mean_abs_shap", ascending=False).to_csv(
        FIGURES_DIR.parent / "shap_importance.csv", index=False
    )
    print("Saved SHAP summary and importance files.")

if __name__ == "__main__":
    main()
