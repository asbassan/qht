from setuptools import setup, find_packages

setup(
    name="qht",
    version="0.1.0",
    description="Quantum-Inspired Hybrid Transformers for CPU-only GPT models",
    author="Your Name",
    author_email="your.email@example.com",
    #url="https://github.com/your-repo/qht",  # optional
    packages=find_packages(exclude=["examples*", "tests*"]),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "matplotlib>=3.0.0",
        "numpy>=1.18.0",
    ],
)