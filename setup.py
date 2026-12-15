from setuptools import find_packages, setup

setup(
    name="sustainable-building-energy-management",
    version="0.1.0",
    description="Building energy forecasting, anomaly monitoring and sustainable energy analytics",
    python_requires=">=3.12,<3.13",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "numpy>=1.26,<3",
        "pandas>=2.2,<3",
        "scipy>=1.12,<2",
        "scikit-learn>=1.5,<2",
        "catboost>=1.2.7,<2",
        "joblib>=1.4,<2",
        "threadpoolctl>=3.5,<4",
        "pyarrow>=16",
        "polars>=2.2,<3",
        "httpx>=0.27,<1",
        "python-dotenv>=1,<2",
        "psutil>=5.9,<8",
        "PyYAML>=6,<7",
        "requests>=2.32,<3",
        "plotly>=5.24,<7",
        "streamlit>=1.40,<2",
    ],
)
