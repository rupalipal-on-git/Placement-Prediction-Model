from flask import Flask, render_template, request
import pickle
import numpy as np
import shap
import logging
import traceback

# ------------------------------
# Logging
# ------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------
# Load model + scaler
# ------------------------------
with open("model.pkl", "rb") as f:
    model, scaler = pickle.load(f)   # make sure model.pkl = (clf, scaler)

# Initialize Flask
app = Flask(__name__)

# ------------------------------
# Feature names (order must match training dataset)
# ------------------------------
feature_names = [
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Certificate_course",
    "Internship_Experience",
    "Communication_Skills",
    "Projects_Completed"
]

# ------------------------------
# SHAP Explainer (KernelExplainer for sklearn linear model)
# ------------------------------
# Using a tiny background (zeros in scaled space). You can replace with real background later.
background = np.zeros((1, len(feature_names)))
explainer = shap.KernelExplainer(model.predict_proba, background)

# ------------------------------
# Utility: Handle number or comma-separated input
# ------------------------------
def count_items(value):
    try:
        return int(value)
    except Exception:
        return len([item.strip() for item in str(value).split(",") if item.strip()])

# safe function to extract a 1D contribution array from shap_values
def extract_shap_contrib(shap_values):
    """
    Return a 1D numpy array (length = n_features) of contributions for class=1 (placed).
    This handles lists, nested arrays, and different ndim layouts from varying shap versions.
    """
    # Avoid any boolean checks on arrays (which cause the ambiguous error).
    # Convert to numpy and inspect ndim/shape explicitly.
    try:
        if isinstance(shap_values, list):
            # Common case: list of arrays per class
            logger.info(f"shap_values is list of len={len(shap_values)}")
            if len(shap_values) >= 2:
                arr = np.array(shap_values[1])  # class=1 contributions
            else:
                arr = np.array(shap_values[0])
        else:
            arr = np.array(shap_values)

        logger.info(f"shap_values -> numpy arr with ndim={arr.ndim}, shape={arr.shape}")

        # Interpret shapes:
        if arr.ndim == 3:
            # possible layout: (n_classes, n_samples, n_features)
            if arr.shape[0] >= 2:
                out = arr[1, 0, :]
            else:
                out = arr[0, 0, :]
        elif arr.ndim == 2:
            # possible layout: (n_samples, n_features) or (n_classes, n_features)
            if arr.shape[0] == 1:
                out = arr[0, :]
            elif arr.shape[0] == len(feature_names):
                # ambiguous: treat as 1D contributions already transposed
                out = arr.reshape(-1)[:len(feature_names)]
            else:
                # e.g. (n_classes, n_features) choose class 1 if exists
                if arr.shape[0] >= 2:
                    out = arr[1, :]
                else:
                    out = arr[0, :]
        elif arr.ndim == 1:
            # shape (n_features,)
            out = arr
        else:
            out = arr.reshape(-1)[:len(feature_names)]

        out = np.array(out, dtype=float).reshape(-1)
        if out.size != len(feature_names):
            raise ValueError(f"Extracted SHAP contrib length {out.size} doesn't match feature count {len(feature_names)}")
        return out

    except Exception as ex:
        # Re-raise so caller can fallback
        logger.exception("Failed to extract SHAP contributions")
        raise

# ------------------------------
# Routes
# ------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    explanation = None

    if request.method == "POST":
        try:
            # Collect inputs
            iq = float(request.form["iq"])
            prev_sem = float(request.form["prev_sem"])
            cgpa = float(request.form["cgpa"])
            certificate = count_items(request.form["certificate"])
            internship = count_items(request.form["internship"])
            comm_skill = float(request.form["comm_skill"])
            project = count_items(request.form["project"])

            # Prepare feature vector (unscaled)
            features = np.array([[iq, prev_sem, cgpa, certificate,
                                  internship, comm_skill, project]])

            # Scale features (use saved scaler)
            features_scaled = scaler.transform(features)

            # Predict
            prob = float(model.predict_proba(features_scaled)[0][1])
            result = int(model.predict(features_scaled)[0])

            prediction = "✅ Student May Get Placed" if result == 1 else "❌ Student May Not Get Placed"
            probability = f"Confidence: {prob*100:.2f}%"

            # Try SHAP explanation first (with explicit nsamples to speed up)
            try:
                logger.info("Calling explainer.shap_values(...)")
                shap_values = explainer.shap_values(features_scaled, nsamples=50)
                contrib_arr = extract_shap_contrib(shap_values)
                logger.info(f"SHAP contrib_arr: shape={contrib_arr.shape}, values={contrib_arr.tolist()}")
            except Exception as shap_exc:
                # Log and fallback to linear coef * scaled_features (safe)
                logger.exception("SHAP explainer failed; falling back to coef*features scaled")
                # For logistic regression linear contribution in log-odds: coef * x
                try:
                    coef = np.array(model.coef_)[0]   # shape (n_features,)
                    contrib_arr = coef * features_scaled[0]
                    logger.info(f"Fallback contrib_arr from coef: {contrib_arr.tolist()}")
                except Exception:
                    # If even fallback fails, raise original shap exception
                    logger.exception("fallback also failed")
                    raise shap_exc

            # Map contributions to feature names
            contributions = dict(zip(feature_names, contrib_arr.tolist()))
            # Sort by contribution (ascending: most negative first)
            sorted_contrib = sorted(contributions.items(), key=lambda x: x[1])

            if result == 0:  # Not Placed → show top 3 lacking
                weakest = [f"{feat} (impact {val:.2f})" for feat, val in sorted_contrib[:3]]
                explanation = "Lacking factors: " + ", ".join(weakest)
            else:  # Placed → show top 2 strongest
                strongest = [f"{feat} (impact {val:.2f})" for feat, val in sorted_contrib[-2:]]
                explanation = "Strongest positive factors: " + ", ".join(strongest)

        except Exception as e:
            # Log full traceback to server console for debugging
            logger.error("Exception in / route: %s", traceback.format_exc())
            prediction = f"Error: {str(e)}"
            probability = None
            explanation = "Check server console for full traceback."

    return render_template("index.html",
                           prediction=prediction,
                           probability=probability,
                           explanation=explanation)


# ------------------------------
# Run Flask
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True)
