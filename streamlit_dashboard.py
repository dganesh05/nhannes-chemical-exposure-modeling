import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, PrecisionRecallDisplay
from sklearn.decomposition import PCA
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=ConvergenceWarning)
np.random.seed(42)

st.set_page_config(page_title="NHANES Exposure Dashboard (Horizontal Tabs)", layout="wide")

@st.cache_data
def load_data():
    cycles = {
        "2005-2006": "D",
        "2007-2008": "E",
        "2009-2010": "F"
    }
    outcome_cols = ['MCQ160C', 'MCQ160E', 'MCQ160F', 'MCQ160B', 'MCQ160M', 'MCQ160K']
    merged = {}
    
    def categorize_smoking(row):
        if row['SMQ020'] == 2.0:
            return "Never"
        elif row['SMQ020'] == 1.0 and row['SMQ040'] == 3.0:
            return "Former"
        elif row['SMQ020'] == 1.0 and row['SMQ040'] in [1.0, 2.0]:
            return "Current"
        else:
            return np.nan
            
    for cycle_name, letter in cycles.items():
        csv_path = f"merged_data_{cycle_name.replace('-', '_')}.csv"
        
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            for col in outcome_cols:
                df[col] = df[col].replace({2.0: 0.0, 1.0: 1.0})
            merged[cycle_name] = df
            continue
            
        try:
            df_lab = pd.read_sas(f"data/laboratory/PP_{letter}.xpt", format="xport")[['SEQN', 'URXDCB', 'URX14D']]
            df_mcq = pd.read_sas(f"data/questionnaire/MCQ_{letter}.xpt", format="xport")[['SEQN'] + outcome_cols]
            df_demo = pd.read_sas(f"data/demographics/DEMO_{letter}.xpt", format="xport")[['SEQN', 'RIDAGEYR']]
            df_bmx = pd.read_sas(f"data/examination/BMX_{letter}.xpt", format="xport")[['SEQN', 'BMXBMI']]
            df_smq = pd.read_sas(f"data/smoking/SMQ_{letter}.xpt", format="xport")[['SEQN', 'SMQ020', 'SMQ040']]
            
            df = (df_lab.merge(df_mcq, on="SEQN", how="inner")
                        .merge(df_demo, on="SEQN", how="inner")
                        .merge(df_bmx, on="SEQN", how="inner")
                        .merge(df_smq, on="SEQN", how="inner"))
            
            df['smoking_status'] = df.apply(categorize_smoking, axis=1)
            
            df['smoking_status'] = pd.Categorical(
                df['smoking_status'], 
                categories=['Never', 'Current', 'Former'], 
                ordered=True
            )
            
            df = pd.get_dummies(df, columns=['smoking_status'], drop_first=True)
            
            for col in ['smoking_status_Current', 'smoking_status_Former']:
                if col not in df.columns:
                    df[col] = 0
                df[col] = df[col].astype(int)
            
            df = df.drop(columns=['SMQ020', 'SMQ040'])
            
            essential_features = ['URXDCB', 'URX14D', 'RIDAGEYR', 'BMXBMI']
            df = df.dropna(subset=essential_features + outcome_cols)
            
            for col in outcome_cols:
                df = df[~df[col].isin([7.0, 9.0])]
                df[col] = df[col].replace({1.0: 1.0, 2.0: 0.0})
            
            df.to_csv(csv_path, index=False)
            
        except Exception as e:
            st.error(f"Error processing cycle {cycle_name}: {e}")
            df = pd.DataFrame()
            
        merged[cycle_name] = df
        
    return merged

data_dict = load_data()
cycles = list(data_dict.keys())
if not cycles:
    st.error("No data found. Place merged CSVs in the project root or ensure 'data/' XPT files are present.")
    st.stop()

st.markdown(
    """
    <style>
    .header-container{position:sticky; top:0; z-index:999; display:flex; align-items:center; gap:16px;
      padding:10px 16px; background:#2b3036; color:#ffffff; border-bottom:1px solid rgba(255,255,255,0.04)}
    div[data-testid="stSegmentedControl"] {max-width:100%}
    div[data-testid="stSegmentedControl"] > div {background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08)}
    div[data-testid="stSegmentedControl"] label {color:#ffffff}
    div[data-baseweb="select"]{background:transparent}
    .stSelectbox label, .stSegmentedControl label{color:#ffffff}
    </style>
    """,
    unsafe_allow_html=True,
)

header_cols = st.columns([4.2, 1.8], gap="small")
with header_cols[0]:
    selected_tab = st.segmented_control(
        "",
        ["1. Data Overview", "2. Data Visualization (EDA)", "3. Predictive Modeling"],
        default="1. Data Overview",
        label_visibility="collapsed",
    )
with header_cols[1]:
    filter_cols = st.columns([1.05, 1.75], gap="small")
    with filter_cols[0]:
        st.markdown("<div style='padding-top:0.55rem; color:#ffffff; white-space:nowrap;'>Select Release Cycle</div>", unsafe_allow_html=True)
    with filter_cols[1]:
        selected_cycle = st.selectbox("", cycles, label_visibility="collapsed")

current_df = data_dict[selected_cycle]
app_mode = selected_tab

if app_mode == "1. Data Overview":
    st.header("Data Overview")
    st.write(f"Showing all fields for: {selected_cycle}")
    
    display_labels = {
        'SEQN': 'Participant ID',
        'URXDCB': '2,4-DCP (µg/L)',
        'URX14D': '2,5-DCP (µg/L)',
        'MCQ160C': 'Coronary Heart Disease',
        'MCQ160E': 'Heart Attack',
        'MCQ160F': 'Stroke',
        'MCQ160B': 'Congestive Heart Failure',
        'MCQ160M': 'Thyroid',
        'MCQ160K': 'Chronic Bronchitis',
        'RIDAGEYR': 'Age (years)',
        'BMXBMI': 'Body Mass Index (kg/m²)',
        'smoking_status_Current': 'Current Smoker',
        'smoking_status_Former': 'Former Smoker'
    }

    chemical_cols = ['URXDCB', 'URX14D']
    confounder_cols = ['RIDAGEYR', 'BMXBMI', 'smoking_status_Current', 'smoking_status_Former']
    outcome_cols = ['MCQ160C', 'MCQ160E', 'MCQ160F', 'MCQ160B', 'MCQ160M', 'MCQ160K']
    
    grouped_cols = [
        col for col in chemical_cols + confounder_cols + outcome_cols
        if col in current_df.columns
    ]
    remaining_cols = [
        col for col in current_df.columns
        if col not in grouped_cols and col != 'SEQN'
    ]
    ordered_cols = (['SEQN'] if 'SEQN' in current_df.columns else []) + grouped_cols + remaining_cols
    current_df = current_df[ordered_cols]

    if 'SEQN' in current_df.columns:
        current_df['SEQN'] = pd.to_numeric(current_df['SEQN'], errors='coerce').round().astype('Int64')

    show_labels = st.checkbox("Enable human-readable labels", value=True)
    if show_labels:
        current_df = current_df.rename(columns=display_labels)
        for col in ['Coronary Heart Disease', 'Heart Attack', 'Stroke', 'Congestive Heart Failure', 'Thyroid', 'Chronic Bronchitis', 'Current Smoker', 'Former Smoker']:
            if col in current_df.columns:
                current_df[col] = current_df[col].map({1.0: 'Yes', 0.0: 'No'}).fillna(current_df[col])
    
    # Soft color-coding by variable group to improve readability
    if show_labels:
        chem_display = [display_labels[c] for c in chemical_cols if c in display_labels and display_labels[c] in current_df.columns]
        conf_display = [display_labels[c] for c in confounder_cols if c in display_labels and display_labels[c] in current_df.columns]
        out_display = [display_labels[c] for c in outcome_cols if c in display_labels and display_labels[c] in current_df.columns]
    else:
        chem_display = [c for c in chemical_cols if c in current_df.columns]
        conf_display = [c for c in confounder_cols if c in current_df.columns]
        out_display = [c for c in outcome_cols if c in current_df.columns]

    style_map = {}
    style_map.update({c: 'background-color: rgba(70, 130, 180, 0.18);' for c in chem_display})
    style_map.update({c: 'background-color: rgba(255, 165, 0, 0.16);' for c in conf_display})
    style_map.update({c: 'background-color: rgba(46, 139, 87, 0.16);' for c in out_display})

    numeric_cols = current_df.select_dtypes(include=[np.number]).columns.tolist()

    def compact_num(x):
        if pd.isna(x):
            return ""
        if isinstance(x, (int, np.integer)):
            return f"{int(x)}"
        if isinstance(x, (float, np.floating)):
            if float(x).is_integer():
                return f"{int(x)}"
            return f"{x:.2f}".rstrip('0').rstrip('.')
        return x

    styled_df = current_df.style.set_properties(**{'color': '#f1f1f1'})
    if numeric_cols:
        styled_df = styled_df.format({col: compact_num for col in numeric_cols})
    for col_name, style in style_map.items():
        styled_df = styled_df.set_properties(subset=[col_name], **{'background-color': style.split(': ')[1].rstrip(';')})

    st.caption("Column groups: blue = chemicals, orange = confounders, green = health outcomes")
    st.dataframe(styled_df, use_container_width=True)

elif app_mode == "2. Data Visualization (EDA)":
    st.header("Exploratory Data Analysis")
    if current_df.empty:
        st.info("No data available for this cycle.")
    else:
        left_col, right_col = st.columns([1, 4], gap="small")
        with left_col:
            exposure_choice = st.selectbox("Exposure variable", ["2,4-DCP", "2,5-DCP"], index=0)
            outcome_col_label = st.selectbox("Health outcome", ['Coronary Heart Disease', 'Heart Attack', 'Stroke', 'Congestive Heart Failure', 'Thyroid', 'Chronic Bronchitis'])
            exposure_choice = {'2,4-DCP': 'URXDCB', '2,5-DCP': 'URX14D'}[exposure_choice]
            outcome_col = {'Coronary Heart Disease': 'MCQ160C',
             'Heart Attack': 'MCQ160E',
             'Stroke': 'MCQ160F',
             'Congestive Heart Failure': 'MCQ160B',
             'Thyroid': 'MCQ160M',
             'Chronic Bronchitis': 'MCQ160K'
            }[outcome_col_label]

        with right_col:
            st.subheader("Exposure Distribution")
            plot_scale = st.checkbox("Enable Log2 scale", value=True)
            
            var = exposure_choice.split()[0]
            values = current_df[var].dropna()
            
            tab_overall, tab_by_outcome = st.tabs(["Overall Distribution", "By Outcome"])
            
            with tab_overall:
                fig_overall, ax_overall = plt.subplots(figsize=(6.5, 3.0))
                exposure_choice_label = "2,4-DCP" if var == "URXDCB" else "2,5-DCP"
                if plot_scale:
                    overall_values = np.log2(values.clip(lower=1e-9))
                    ax_overall.hist(overall_values, bins=30, color='blue', alpha=0.7)
                    ax_overall.set_xlabel(f"Log2 of {exposure_choice_label} (µg/L)")
                else:
                    ax_overall.hist(values, bins=30, color='blue', alpha=0.7)
                    ax_overall.set_xlabel(f"{exposure_choice_label} (µg/L)")
                ax_overall.set_ylabel("Frequency")
                st.pyplot(fig_overall)
            
            with tab_by_outcome:
                plot_df = current_df.dropna(subset=[var, outcome_col])
                fig_outcome, ax_outcome = plt.subplots(figsize=(6.5, 3.2))
                for code, label, color, z in [(0.0, 'Not diagnosed', 'red', 1), (1.0, 'Diagnosed', 'green', 2)]:
                    subset = plot_df[plot_df[outcome_col] == code]
                    outcome_values = subset[var].dropna()
                    if outcome_values.empty:
                        continue
                    if plot_scale:
                        outcome_values = np.log2(outcome_values.clip(lower=1e-9))
                    ax_outcome.hist(outcome_values, bins=24, alpha=0.6, label=label, color=color, zorder=z)
                ax_outcome.set_xlabel(f"{'Log2 of ' if plot_scale else ''}{exposure_choice}")
                ax_outcome.set_ylabel("Frequency")
                ax_outcome.legend(fontsize="small")
                st.pyplot(fig_outcome)

            st.divider()

            st.subheader("Dimensionality Reduction & Feature Variance")
            with st.expander("Advanced: Principal Component Analysis (PCA) Projection"):
                st.write("This PCA transforms all 6 modeling features (Chemicals, Age, BMI, Smoking) into a 2D coordinate system to map the underlying feature space.")
                
                # Fetch all required columns for PCA
                pca_features = ['URXDCB', 'URX14D', 'RIDAGEYR', 'BMXBMI', 'smoking_status_Current', 'smoking_status_Former']
                pca_df = current_df.dropna(subset=pca_features + [outcome_col]).copy()
                
                if len(pca_df) > 0:
                    X_pca = pca_df[pca_features].copy()
                    
                    # Log-transform exposures to prevent skew from breaking the projection
                    X_pca['URXDCB'] = np.log2(X_pca['URXDCB'].clip(lower=1e-9))
                    X_pca['URX14D'] = np.log2(X_pca['URX14D'].clip(lower=1e-9))
                    
                    # PCA requires standard scaled data
                    scaler_pca = StandardScaler()
                    X_scaled = scaler_pca.fit_transform(X_pca)
                    
                    pca = PCA(n_components=2)
                    X_proj = pca.fit_transform(X_scaled)
                    
                    var_explained = pca.explained_variance_ratio_ * 100
                    
                    col_pca1, col_pca2 = st.columns([1.5, 1])
                    with col_pca1:
                        fig_pca, ax_pca = plt.subplots(figsize=(6, 4))
                        scatter = ax_pca.scatter(
                            X_proj[:, 0], X_proj[:, 1], 
                            c=pca_df[outcome_col], 
                            cmap='coolwarm', 
                            alpha=0.6, 
                            edgecolors='k',
                            linewidth=0.5
                        )
                        ax_pca.set_xlabel(f"Principal Component 1 ({var_explained[0]:.1f}% Variance)")
                        ax_pca.set_ylabel(f"Principal Component 2 ({var_explained[1]:.1f}% Variance)")
                        ax_pca.set_title("2D Projection (Blue = Healthy, Red = Diagnosed)")
                        st.pyplot(fig_pca)
                        
                    with col_pca2:
                        st.markdown("**Variance Explained**")
                        st.write(f"- **PC1:** `{var_explained[0]:.2f}%`")
                        st.write(f"- **PC2:** `{var_explained[1]:.2f}%`")
                        st.write(f"- **Total Captured:** `{(var_explained[0] + var_explained[1]):.2f}%`")
                        
                        st.markdown("**Feature Loadings**")
                        st.write("*(Higher absolute value = greater influence)*")
                        loadings = pd.DataFrame(
                            pca.components_.T,
                            columns=['PC1 Weight', 'PC2 Weight'],
                            index=['Log2 2,4-DCP', 'Log2 2,5-DCP', 'Age', 'BMI', 'Current Smoker', 'Former Smoker']
                        )
                        st.dataframe(loadings.style.background_gradient(cmap='coolwarm', axis=None).format("{:.3f}"))

            st.divider()

            st.subheader("Overall Disease Prevalence")
            tab_selected, tab_all = st.tabs(["Selected Outcome", "All Outcomes"])
            
            with tab_selected:
                counts = current_df[outcome_col].value_counts()
                diagnosed = int(counts.get(1.0, 0))
                not_diag = int(counts.get(0.0, 0))
                fig_horiz, ax_horiz = plt.subplots(figsize=(6.5, 2.5))
                ax_horiz.barh(["Diagnosed", "Not Diagnosed"], [diagnosed, not_diag], color=['green', 'red'], alpha=0.8)
                for i, val in enumerate([diagnosed, not_diag]):
                    ax_horiz.text(val + max(diagnosed, not_diag)*0.01, i, str(val), va='center', fontweight='bold')
                ax_horiz.set_xlabel("Number of Participants")
                st.pyplot(fig_horiz)
            
            with tab_all:
                outcomes_list = ['MCQ160C', 'MCQ160E', 'MCQ160F', 'MCQ160B', 'MCQ160M', 'MCQ160K']
                outcome_labels = {
                    'MCQ160C': 'Coronary Heart Disease',
                    'MCQ160E': 'Heart Attack',
                    'MCQ160F': 'Stroke',
                    'MCQ160B': 'Congestive Heart Failure',
                    'MCQ160M': 'Thyroid',
                    'MCQ160K': 'Chronic Bronchitis'
                }
                
                prevalence_data = []
                for col in outcomes_list:
                    counts = current_df[col].value_counts()
                    diagnosed = int(counts.get(1.0, 0))
                    condition_name = outcome_labels.get(col, col)
                    prevalence_data.append({'Condition': condition_name, 'Diagnosed': diagnosed})
                    
                prev_df = pd.DataFrame(prevalence_data)
                fig_bar, ax_bar = plt.subplots(figsize=(6.5, 3.5))
                ax_bar.bar(prev_df['Condition'], prev_df['Diagnosed'], color='green', alpha=0.8)
                plt.xticks(rotation=45, ha='right')
                for i, row in prev_df.iterrows():
                    ax_bar.text(i, row['Diagnosed'] + 5, str(row['Diagnosed']), ha='center', va='bottom', fontweight='bold')
                ax_bar.set_ylabel("Number of Diagnosed Participants")
                st.pyplot(fig_bar)

elif app_mode == "3. Predictive Modeling":
    st.header("Predictive Modeling")
    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns([1.0, 1.0, 1.0, 1.0], vertical_alignment="top")
    with col_cfg1:
        feature_choice = st.radio("Select Primary Exposure:", ["2,4-DCP", "2,5-DCP"])
        feature_var = "URXDCB" if feature_choice == "2,4-DCP" else "URX14D"
    with col_cfg2:
        display_labels = {
            'MCQ160C': 'Coronary Heart Disease',
            'MCQ160E': 'Heart Attack',
            'MCQ160F': 'Stroke',
            'MCQ160B': 'Congestive Heart Failure',
            'MCQ160M': 'Thyroid',
            'MCQ160K': 'Chronic Bronchitis'
        }
        outcome_choice = st.radio("Select Target Outcome:", list(display_labels.keys()), format_func=lambda x: display_labels[x])
    with col_cfg3:
        st.write("Model Complexity (Include Covariates):")
        use_age = st.checkbox("Include Age", value=False)
        use_bmi = st.checkbox("Include BMI", value=False)
        use_smoking = st.checkbox("Include Smoking Status", value=False)
    with col_cfg4:
        model_view = st.radio("Model Type:",["Logistic Regression", "Support Vector Machine", "Neural Network"])

    active_features = [feature_var]
    if use_age:
        active_features.append('RIDAGEYR')
    if use_bmi:
        active_features.append('BMXBMI')
    if use_smoking:
        active_features.extend(['smoking_status_Current', 'smoking_status_Former'])

    model_df = current_df.dropna(subset=active_features + [outcome_choice]).copy()
    
    if model_df.empty:
        st.error("Insufficient data for this combination. Please select another cycle or outcome.")
        st.stop()

    X = model_df[active_features].copy()
    X[feature_var] = np.log2(X[feature_var].clip(lower=1e-9)) 
    y = model_df[outcome_choice].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr_model = LogisticRegression(class_weight='balanced', random_state=42)
    lr_model.fit(X_train_scaled, y_train)

    svm_model = SVC(kernel='rbf', class_weight='balanced', random_state=42, probability=True)
    svm_model.fit(X_train_scaled, y_train)

    nn_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    nn_model.fit(X_train_scaled, y_train)
    
    col_result1, col_result2 = st.columns([1.35, 1.0], gap="large", vertical_alignment="top")

    with col_result1:

        if model_view == "Logistic Regression":
            st.subheader("Logistic Regression")
            st.markdown("**Learned Coefficients:**")
            label_map = {
                'URXDCB': '2,4-DCP',
                'URX14D': '2,5-DCP',
                'RIDAGEYR': 'Age',
                'BMXBMI': 'BMI',
                'smoking_status_Current': 'Current Smoker',
                'smoking_status_Former': 'Former Smoker'
            }
            coef_rows = sorted(
                zip(active_features, lr_model.coef_[0]),
                key=lambda item: abs(item[1]),
                reverse=True,
            )
            for feat, coef in coef_rows:
                label = label_map.get(feat, feat)
                st.write(f"- **{label}:** `{coef:.4f}`")
            st.write(f"- **Intercept:** `{lr_model.intercept_[0]:.4f}`")
            st.markdown("**Interpretation:**")
            coef_val = lr_model.coef_[0][0]
            odds_ratio = np.exp(coef_val)
            direction = "increases" if coef_val > 0 else "decreases"
            st.info(f"Holding all other variables constant, a positive change in the log2 concentration of **{feature_choice}** {direction} the log-odds of **{display_labels[outcome_choice]}**.")            
            st.info(f"**Real-World Odds Ratio:** For every 1 standard deviation increase in {feature_choice}, the odds of being diagnosed with **{display_labels[outcome_choice]}** increase by a factor of **{odds_ratio:.2f}**.")
            y_pred_lr = lr_model.predict(X_test_scaled)
            st.text("Classification Report:")
            st.code(classification_report(y_test, y_pred_lr))

        elif model_view == "Support Vector Machine":
            st.subheader("Support Vector Machine (RBF Kernel)")
            y_pred_svm = svm_model.predict(X_test_scaled)
            result_svm = permutation_importance(svm_model, X_test_scaled, y_test, n_repeats=10, random_state=42, n_jobs=-1, scoring='average_precision')
            clean_labels = [display_labels.get(f, {
                'URXDCB': '2,4-DCP', 'URX14D': '2,5-DCP', 'RIDAGEYR': 'Age', 
                'BMXBMI': 'BMI', 'smoking_status_Current': 'Current Smoker', 'smoking_status_Former': 'Former Smoker'
            }.get(f, f)) for f in active_features]
            importances_svm = pd.DataFrame({
                'Feature': clean_labels,
                'Importance': result_svm.importances_mean
            })
            importances_svm['AbsImportance'] = importances_svm['Importance'].abs()
            importances_svm = importances_svm.sort_values(by='AbsImportance', ascending=False)
            st.markdown("**Feature Importances (Average Precision Decrease):**")
            for _, row in importances_svm.iterrows():
                st.write(f"- **{row['Feature']}:** `{row['Importance']:.4f}`")
            st.markdown("**Interpretation:**")
            top_feature = importances_svm.iloc[0]
            if abs(top_feature['Importance']) > 0.01:
                st.success(f"**Key Non-Linear Driver:** The SVM relies most heavily on **{top_feature['Feature']}**. When we scrambled this data, the model's ability to accurately identify diseased patients (Average Precision) dropped by **{top_feature['Importance']:.4f}**.")
            else:
                st.success(f"**Weak Signal:** Even the most heavily weighted feature (**{top_feature['Feature']}**) barely impacts the model. This indicates the SVM is struggling to find a meaningful mathematical boundary separating the healthy from the sick.")
            st.text("Classification Report:")
            st.code(classification_report(y_test, y_pred_svm))

        elif model_view == "Neural Network":
            st.subheader("Neural Network (MLP)")
            y_pred_nn = nn_model.predict(X_test_scaled)
            result_nn = permutation_importance(nn_model, X_test_scaled, y_test, n_repeats=10, random_state=42, n_jobs=-1, scoring='average_precision')              
            clean_labels = [display_labels.get(f, {
                'URXDCB': '2,4-DCP', 'URX14D': '2,5-DCP', 'RIDAGEYR': 'Age', 
                'BMXBMI': 'BMI', 'smoking_status_Current': 'Current Smoker', 'smoking_status_Former': 'Former Smoker'
            }.get(f, f)) for f in active_features]
            importances_nn = pd.DataFrame({
                'Feature': clean_labels,
                'Importance': result_nn.importances_mean
            })
            importances_nn['AbsImportance'] = importances_nn['Importance'].abs()
            importances_nn = importances_nn.sort_values(by='AbsImportance', ascending=False)
            st.markdown("**Feature Importances (Average Precision Decrease):**")
            for _, row in importances_nn.iterrows():
                st.write(f"- **{row['Feature']}:** `{row['Importance']:.4f}`")
            st.markdown("**Interpretation:**")
            top_feature = importances_nn.iloc[0]
            if abs(top_feature['Importance']) > 0.01:
                st.error(f"**Key Neural Driver:** The Deep Learning model prioritized **{top_feature['Feature']}**. Shuffling this variable degraded the network's precision by **{top_feature['Importance']:.4f}**.")
            else:
                st.error(f"**Majority-Class Trap:** The Neural Network failed to find strong predictors (Max drop: **{top_feature['Importance']:.4f}**). Because MLPs don't natively support class balancing, it likely ignored the features and simply guessed 'Not Diagnosed' for everyone to artificially inflate its raw accuracy.")
            st.text("Classification Report:")
            st.code(classification_report(y_test, y_pred_nn))

    with col_result2:
        st.subheader("Precision-Recall Comparison")
        fig_pr, ax_pr = plt.subplots(figsize=(4.8, 2.8))
        
        def plot_with_emphasis(model, X_test, y_test, model_name, color, is_active):
            alpha = 1.0 if is_active else 0.3
            line_width = 2.5 if is_active else 1.0
            display = PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax_pr, name=model_name, color=color)
            # Adjust the line properties
            display.line_.set_alpha(alpha)
            display.line_.set_linewidth(line_width)
        
        lr_active = model_view == "Logistic Regression"
        svm_active = model_view == "Support Vector Machine"
        nn_active = model_view == "Neural Network"
        
        plot_with_emphasis(lr_model, X_test_scaled, y_test, "Logistic Reg", "blue", lr_active)
        plot_with_emphasis(svm_model, X_test_scaled, y_test, "SVM", "green", svm_active)
        plot_with_emphasis(nn_model, X_test_scaled, y_test, "Neural Net", "red", nn_active)
        
        ax_pr.legend(
            loc="upper right",
            fontsize=8,
            handlelength=1.8,
            handletextpad=0.5,
            labelspacing=0.35,
            borderpad=0.4,
        )
        st.pyplot(fig_pr, use_container_width=False)

        st.subheader(f"Live Patient Risk Simulator: {display_labels[outcome_choice]}")

        sim_col1, sim_col2 = st.columns(2)
        sim_data = {}

        with sim_col1:
            sim_chem = st.slider(f"Log2 of {feature_choice} Exposure (µg/L)", min_value=-5.0, max_value=15.0, value=0.0, step=0.5)
            sim_data[feature_var] = sim_chem
            if use_age:
                sim_age = st.slider("Patient Age (Years)", min_value=20, max_value=85, value=45)
                sim_data['RIDAGEYR'] = sim_age

        with sim_col2:
            if use_bmi:
                sim_bmi = st.slider("Body Mass Index (BMI)", min_value=15.0, max_value=55.0, value=25.0, step=0.5)
                sim_data['BMXBMI'] = sim_bmi
            if use_smoking:
                sim_smoke = st.radio("Smoking Status", ["Never", "Former", "Current"], horizontal=True)
                sim_data['smoking_status_Current'] = 1 if sim_smoke == "Current" else 0
                sim_data['smoking_status_Former'] = 1 if sim_smoke == "Former" else 0

        sim_df = pd.DataFrame([sim_data])[active_features]
        sim_scaled = scaler.transform(sim_df)
        prob_lr = lr_model.predict_proba(sim_scaled)[0][1]
        prob_svm = svm_model.predict_proba(sim_scaled)[0][1]
        prob_nn = nn_model.predict_proba(sim_scaled)[0][1]

        sim_res_col1, sim_res_col2, sim_res_col3 = st.columns(3)

        def render_risk_box(col, title, prob, is_active, active_color):
            bg = active_color if is_active else "#2f2f33"
            text_color = "#ffffff"
            html = f"""
            <div style="padding:14px;border-radius:10px;background:{bg};color:{text_color};height:95px;display:flex;flex-direction:column;justify-content:space-between;">
              <div style="font-weight:600;font-size:15px">{title}</div>
              <div style="font-size:22px;font-weight:700;margin-top:4px">{prob * 100:.1f}% Risk</div>
            </div>
            """
            col.markdown(html, unsafe_allow_html=True)
            col.progress(prob)

        render_risk_box(sim_res_col1, "Logistic Regression", prob_lr, lr_active, "#1f78b4")
        render_risk_box(sim_res_col2, "Support Vector Machine", prob_svm, svm_active, "#2ca02c")
        render_risk_box(sim_res_col3, "Neural Network (MLP)", prob_nn, nn_active, "#d62728")