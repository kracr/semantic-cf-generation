import streamlit as st
import pandas as pd
import requests
import pickle

st.set_page_config(page_title="Semantic CF Generator", layout="wide")

st.title("Semantic Counterfactual (SCE) Generator")
st.write("Generate counterfactual patients that strictly adhere to medical ontology boundaries.")

# Feature names will be loaded after target selection below

st.sidebar.header("Model Selection")
target_name = st.sidebar.selectbox("Target Outcome", ["y_vent", "y_vaso"], format_func=lambda x: "Mechanical Ventilation (y_vent)" if x == "y_vent" else "Vasopressors (y_vaso)")
model_type = st.sidebar.selectbox("Choose Counterfactual Generator", ["SCEDiCE", "CFVAE"])
st.sidebar.markdown("---")

# Load feature names dynamically based on the selected target
try:
    with open(f"models/preprocessor_{target_name}.pkl", 'rb') as f:
        prep = pickle.load(f)
        cat_cols = prep.get('cat_cols')
        cont_cols = prep.get('cont_cols')
        encoder = prep.get('encoder')
        scaler = prep.get('scaler')
        feature_names = list(encoder.get_feature_names_out(cat_cols)) + cont_cols
except Exception as e:
    st.error("Could not load preprocessor. Did you run train_models.py?")
    st.stop()

st.sidebar.header("Input Patient Data")
st.sidebar.write("Enter real patient values")

gender_ui = st.sidebar.selectbox("Gender", ["Male", "Female"])

input_features = []
for fname in feature_names:
    # If the feature is gender, automatically set the one-hot encoded math values
    # instead of confusing the user with a slider.
    if "gender" in fname.lower():
        if fname.endswith("_M"):
            val = 1.0 if gender_ui == "Male" else 0.0
        elif fname.endswith("_F"):
            val = 1.0 if gender_ui == "Female" else 0.0
        else:
            val = 0.0
    else:
        # Show normal sliders for continuous features using real medical values
        try:
            idx = cont_cols.index(fname)
            min_val = float(scaler.data_min_[idx])
            max_val = float(scaler.data_max_[idx])
            # Set slider with real values
            val_real = st.sidebar.slider(fname, min_value=min_val, max_value=max_val, value=min_val + (max_val - min_val) / 2.0)
            
            # Scale it down to [0, 1] behind the scenes for the AI math
            val = (val_real - min_val) / (max_val - min_val) if max_val > min_val else 0.0
        except ValueError:
            val = st.sidebar.slider(fname, 0.0, 1.0, 0.5)
            
    input_features.append(val)

if st.sidebar.button("Generate Counterfactual"):
    with st.spinner(f"Optimizing using {model_type}..."):
        try:
            payload = {"features": input_features, "model_type": model_type, "target_name": target_name}
            
            # Hit the FastAPI backend
            response = requests.post("http://127.0.0.1:8000/generate_cf", json=payload)
            data = response.json()
            
            if response.status_code == 200 and data.get("status") == "success":
                st.success("Counterfactual Generated!")
                
                st.subheader("Results Overview")
                col1, col2 = st.columns(2)
                
                ovs_score = data["ontological_violation_score"]
                pred = data["prediction"]
                
                # We use a tolerance of 0.01 because gradient descent rarely hits absolute mathematical zero
                col1.metric("Ontological Violation Score (OVS)", f"{ovs_score:.4f}", "- perfectly valid" if ovs_score <= 0.01 else "! invalid")
                col2.metric("Target Prediction", f"{pred:.4f}", "Successful CF" if pred > 0.5 else "Failed CF")
                
                if ovs_score > 0.01:
                    st.error("Warning: The generated patient violates the Clinical Measurement Ontology (CMO) bounds!")
                else:
                    st.success("The generated patient is 100% physiologically valid according to the ontology.")
                    
                st.subheader("Feature Transitions")
                
                # Unscale the numbers back to real medical values for the presentation table
                def unscale(features):
                    real_vals = []
                    for i, fname in enumerate(feature_names):
                        if "gender" in fname.lower():
                            real_vals.append(features[i])
                        else:
                            try:
                                idx = cont_cols.index(fname)
                                min_val = float(scaler.data_min_[idx])
                                max_val = float(scaler.data_max_[idx])
                                real_vals.append(features[i] * (max_val - min_val) + min_val)
                            except ValueError:
                                real_vals.append(features[i])
                    return real_vals
                
                df_trans = pd.DataFrame({
                    "Feature": feature_names, 
                    "Original (Real Values)": unscale(input_features), 
                    "Counterfactual (Real Values)": unscale(data["generated_cf"])
                })
                # Show only features that changed
                df_changed = df_trans[abs(df_trans["Original (Real Values)"] - df_trans["Counterfactual (Real Values)"]) > 0.01]
                st.table(df_changed if not df_changed.empty else df_trans)
            else:
                st.error(f"Backend Error: {data}")
            
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to backend! Is FastAPI running in the other terminal (`uvicorn src.api:app`)?")
        except Exception as e:
            st.error(f"Error: {e}")
