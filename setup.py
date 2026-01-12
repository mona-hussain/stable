from setuptools import setup, find_packages

# Read the long description from README.md
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Configure setup
setup(
    name="stable",
    version="1.0.0",
    description="stable package for force plate data analysis.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Mona Y. Hussain",
    author_email="mona.hussain@protonmail.com",
    license="MIT",
    url="https://github.com/mona-hussain/stable",
    packages=find_packages(
        include=["core", "core.*", "data", "data.*", "scripts", "scripts.*"]
    ),
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: C",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy",
        "scipy",
        # Add other dependencies here
    ],
)
