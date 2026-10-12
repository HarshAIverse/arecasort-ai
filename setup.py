from setuptools import setup, find_packages

setup(
    name="arecasort-ai",
    version="1.0.0",
    author="Harshal Suryavanshi",
    author_email="harshalsuryavanshi1106@gmail.com",
    description="ArecaSort AI: An AI-Powered Automated Areca Nut Quality Grading and Sorting System",
    url="https://github.com/HarshAIverse/ArecaSort-AI",
    license="MIT",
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