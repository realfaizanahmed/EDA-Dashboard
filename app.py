
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from io import BytesIO

st.set_page_config(
    page_title="Data Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Data Analysis Dashboard")
st.markdown("Upload your dataset and automatically explore, analyze, and visualize your data.")

st.sidebar.title("Dashboard Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx", "xls"]
)


@st.cache_data
def load_data(file, file_name):
    if file_name.endswith(".csv"):
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="latin1")

    return pd.read_excel(file)


def get_data_quality(data):
    missing = data.isnull().sum()
    duplicates = data.duplicated().sum()

    return pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Missing Values": missing.values,
        "Missing %": (missing.values / len(data) * 100).round(2),
        "Unique Values": data.nunique().values
    })


def detect_outliers(data):
    numeric_data = data.select_dtypes(include=np.number)

    results = []

    for column in numeric_data.columns:
        q1 = numeric_data[column].quantile(0.25)
        q3 = numeric_data[column].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = (
            (numeric_data[column] < lower) |
            (numeric_data[column] > upper)
        ).sum()

        results.append({
            "Column": column,
            "Lower Bound": lower,
            "Upper Bound": upper,
            "Outliers": count
        })

    return pd.DataFrame(results)


def create_excel(data):
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        data.to_excel(writer, index=False, sheet_name="Dataset")

    return output.getvalue()


if uploaded_file is None:
    st.info("👈 Upload a CSV or Excel file to start analyzing your data.")

    st.subheader("What can this dashboard analyze?")

    col1, col2, col3 = st.columns(3)

    col1.metric("File Formats", "3")
    col2.metric("Chart Types", "10+")
    col3.metric("Analysis Sections", "8")

    st.stop()


try:
    df = load_data(uploaded_file, uploaded_file.name)

    if df.empty:
        st.error("The uploaded file contains no data.")
        st.stop()

except Exception as e:
    st.error(f"Unable to read file: {e}")
    st.stop()


numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

date_columns = df.select_dtypes(
    include=["datetime", "datetimetz"]
).columns.tolist()


st.sidebar.success("Dataset loaded successfully!")

st.sidebar.write(f"Rows: {df.shape[0]:,}")
st.sidebar.write(f"Columns: {df.shape[1]:,}")

if df.empty:
    st.warning("The dataset contains no records.")
    st.stop()


# Dashboard Metrics

st.header("📌 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Rows", f"{df.shape[0]:,}")
col2.metric("Total Columns", f"{df.shape[1]:,}")
col3.metric("Missing Values", f"{df.isnull().sum().sum():,}")
col4.metric("Duplicate Rows", f"{df.duplicated().sum():,}")


# Navigation

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "Overview",
    "Data Explorer",
    "Statistics",
    "Visualizations",
    "Relationships",
    "Data Quality",
    "Outliers",
    "Export"
])


# 1. Overview

with tab1:

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Column Data Types")

        type_counts = df.dtypes.astype(str).value_counts()

        fig = px.pie(
            names=type_counts.index,
            values=type_counts.values,
            hole=0.4,
            title="Distribution of Data Types"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Missing Values")

        missing = df.isnull().sum()
        missing = missing[missing > 0]

        if not missing.empty:
            fig = px.bar(
                x=missing.index,
                y=missing.values,
                labels={"x": "Columns", "y": "Missing Values"},
                title="Missing Values by Column"
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No missing values found.")

    st.subheader("Automatic Dataset Summary")

    st.write(f"**Numerical Columns:** {len(numeric_columns)}")
    st.write(f"**Categorical Columns:** {len(categorical_columns)}")
    st.write(f"**Date Columns:** {len(date_columns)}")


# 2. Data Explorer

with tab2:

    st.subheader("Explore Your Dataset")

    selected_columns = st.multiselect(
        "Select columns",
        options=df.columns.tolist(),
        default=df.columns.tolist()
    )

    filtered_df = df[selected_columns]

    st.dataframe(filtered_df, use_container_width=True)

    st.subheader("Filter Dataset")

    filter_column = st.selectbox(
        "Choose a column to filter",
        ["None"] + df.columns.tolist()
    )

    if filter_column != "None":

        if df[filter_column].dtype == "object" or str(df[filter_column].dtype) == "category":

            values = st.multiselect(
                "Select values",
                df[filter_column].dropna().unique().tolist()
            )

            if values:
                filtered_df = filtered_df[
                    df[filter_column].isin(values)
                ]

        elif pd.api.types.is_numeric_dtype(df[filter_column]):

            minimum = float(df[filter_column].min())
            maximum = float(df[filter_column].max())

            if minimum < maximum:
                selected_range = st.slider(
                    "Select numerical range",
                    min_value=minimum,
                    max_value=maximum,
                    value=(minimum, maximum)
                )

                filtered_df = df[
                    df[filter_column].between(*selected_range)
                ]

    st.write(f"Filtered records: {len(filtered_df):,}")

    st.dataframe(filtered_df, use_container_width=True)


# 3. Statistical Analysis

with tab3:

    st.subheader("Numerical Statistical Analysis")

    if numeric_columns:

        st.dataframe(
            df[numeric_columns].describe().T,
            use_container_width=True
        )

        st.subheader("Additional Statistics")

        additional_stats = pd.DataFrame({
            "Mean": df[numeric_columns].mean(),
            "Median": df[numeric_columns].median(),
            "Mode": df[numeric_columns].mode().iloc[0],
            "Variance": df[numeric_columns].var(),
            "Standard Deviation": df[numeric_columns].std(),
            "Skewness": df[numeric_columns].skew(),
            "Kurtosis": df[numeric_columns].kurtosis()
        })

        st.dataframe(additional_stats, use_container_width=True)

    else:
        st.warning("No numerical columns found.")

    st.subheader("Categorical Statistics")

    if categorical_columns:

        for column in categorical_columns:

            with st.expander(f"Analysis: {column}"):

                st.write("Unique Values:", df[column].nunique())

                st.write(
                    df[column].value_counts().head(20)
                )

    else:
        st.info("No categorical columns found.")


# 4. Visualizations

with tab4:

    st.subheader("Interactive Data Visualization")

    if not numeric_columns and not categorical_columns:
        st.warning("No supported numerical or categorical columns found.")

    else:

        chart_type = st.selectbox(
            "Choose Chart Type",
            [
                "Histogram",
                "Bar Chart",
                "Pie Chart",
                "Box Plot",
                "Violin Plot",
                "Scatter Plot",
                "Line Chart",
                "Area Chart"
            ]
        )

        if chart_type == "Histogram":

            column = st.selectbox("Select column", numeric_columns)

            fig = px.histogram(
                df,
                x=column,
                marginal="box",
                title=f"Distribution of {column}"
            )

        elif chart_type == "Bar Chart":

            column = st.selectbox(
                "Select categorical column",
                categorical_columns
            )

            counts = df[column].value_counts().head(30).reset_index()
            counts.columns = [column, "Count"]

            fig = px.bar(
                counts,
                x=column,
                y="Count",
                title=f"Frequency of {column}"
            )

        elif chart_type == "Pie Chart":

            column = st.selectbox(
                "Select categorical column",
                categorical_columns
            )

            counts = df[column].value_counts().head(15).reset_index()
            counts.columns = [column, "Count"]

            fig = px.pie(
                counts,
                names=column,
                values="Count",
                title=f"Distribution of {column}"
            )

        elif chart_type == "Box Plot":

            column = st.selectbox("Select numerical column", numeric_columns)

            fig = px.box(
                df,
                y=column,
                points="outliers",
                title=f"Box Plot: {column}"
            )

        elif chart_type == "Violin Plot":

            column = st.selectbox("Select numerical column", numeric_columns)

            fig = px.violin(
                df,
                y=column,
                box=True,
                points="all",
                title=f"Violin Plot: {column}"
            )

        elif chart_type == "Scatter Plot":

            if len(numeric_columns) < 2:
                st.warning("Scatter plot requires at least two numerical columns.")
                fig = None
            else:
                x = st.selectbox("X Axis", numeric_columns)
                y = st.selectbox(
                    "Y Axis",
                    [c for c in numeric_columns if c != x]
                )

                fig = px.scatter(
                    df,
                    x=x,
                    y=y,
                    color=categorical_columns[0] if categorical_columns else None,
                    title=f"{x} vs {y}"
                )

        elif chart_type == "Line Chart":

            if numeric_columns:
                x = st.selectbox(
                    "X Axis",
                    df.columns.tolist()
                )

                y = st.selectbox(
                    "Y Axis",
                    numeric_columns
                )

                fig = px.line(
                    df,
                    x=x,
                    y=y,
                    title=f"{y} Trend"
                )
            else:
                fig = None

        else:

            if numeric_columns:
                x = st.selectbox(
                    "X Axis",
                    df.columns.tolist()
                )

                y = st.selectbox(
                    "Y Axis",
                    numeric_columns
                )

                fig = px.area(
                    df,
                    x=x,
                    y=y,
                    title=f"{y} Area Chart"
                )
            else:
                fig = None

        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)


# 5. Relationships

with tab5:

    st.subheader("Correlation and Relationships")

    if len(numeric_columns) >= 2:

        correlation = df[numeric_columns].corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            aspect="auto",
            title="Correlation Heatmap"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Correlation Matrix")

        st.dataframe(correlation, use_container_width=True)

        st.subheader("Compare Two Variables")

        col1, col2 = st.columns(2)

        with col1:
            x = st.selectbox("First Variable", numeric_columns)

        with col2:
            y = st.selectbox(
                "Second Variable",
                [c for c in numeric_columns if c != x]
            )

        correlation_value = df[x].corr(df[y])

        st.metric(
            "Pearson Correlation",
            f"{correlation_value:.4f}"
        )

        fig = px.scatter(
            df,
            x=x,
            y=y,
            trendline="ols",
            title=f"Relationship between {x} and {y}"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("At least two numerical columns are required.")


# 6. Data Quality

with tab6:

    st.subheader("Data Quality Report")

    quality = get_data_quality(df)

    st.dataframe(quality, use_container_width=True)

    st.subheader("Duplicate Records")

    st.write(f"Total duplicate rows: {df.duplicated().sum()}")

    st.subheader("Missing Value Analysis")

    missing_data = df.isnull().sum()

    missing_data = missing_data[missing_data > 0]

    if not missing_data.empty:

        fig = px.bar(
            x=missing_data.index,
            y=missing_data.values,
            title="Missing Values"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.success("Your dataset has no missing values.")

    st.subheader("Clean Dataset")

    if st.button("Remove Duplicates"):

        clean_df = df.drop_duplicates()

        st.success(
            f"Removed {len(df) - len(clean_df)} duplicate rows."
        )

        st.download_button(
            "Download Clean CSV",
            clean_df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )


# 7. Outlier Detection

with tab7:

    st.subheader("Outlier Detection")

    if numeric_columns:

        outlier_results = detect_outliers(df)

        st.dataframe(
            outlier_results,
            use_container_width=True
        )

        selected_column = st.selectbox(
            "Select column for outlier visualization",
            numeric_columns
        )

        fig = px.box(
            df,
            y=selected_column,
            points="outliers",
            title=f"Outlier Analysis: {selected_column}"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "Outliers are detected using the IQR method. "
            "An outlier is a value below Q1 - 1.5 × IQR "
            "or above Q3 + 1.5 × IQR."
        )

    else:
        st.warning("No numerical columns available.")


# 8. Export

with tab8:

    st.subheader("Download Your Analysis Data")

    st.write("Export your original or cleaned dataset.")

    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name="dataset.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Excel",
        create_excel(df),
        file_name="dataset.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.subheader("Statistical Report")

    if numeric_columns:

        report = df[numeric_columns].describe().T

        st.download_button(
            "Download Statistical Report",
            report.to_csv().encode("utf-8"),
            file_name="statistical_report.csv",
            mime="text/csv"
        )

st.sidebar.markdown("---")
st.sidebar.caption("Data Analysis Dashboard | Built with Streamlit")