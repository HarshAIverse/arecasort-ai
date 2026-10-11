from setuptools import setup, find_packages

setup(
    name="arecaverse",
    version="1.0.0",
    author="Harshal Suryavanshi",
    author_email="harshalsuryavanshi1106@gmail.com",
    description="Arecanut Quality Processing and Classification using Machine Learning and Computer Vision",
    url="https://github.com/HarshAIverse/Arecaverse-main",
    packages=find_packages(),
    install_requires=[
        "opencv-python",
        "pandas",
        "numpy",
        "scikit-learn",
        "matplotlib",
        "Pillow",
        "streamlit",
        "rembg",
        "onnxruntime",
        "python-dotenv",
        "requests"
    ],
    python_requires=">=3.9",
)