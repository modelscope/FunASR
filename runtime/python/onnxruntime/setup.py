# -*- encoding: utf-8 -*-
from pathlib import Path
import setuptools


def get_readme():
    root_dir = Path(__file__).resolve().parent
    readme_path = str(root_dir / "README.md")
    print(readme_path)
    with open(readme_path, "r", encoding="utf-8") as f:
        readme = f.read()
    return readme


MODULE_NAME = "funasr_onnx"
VERSION_NUM = "0.4.13"

setuptools.setup(
    name=MODULE_NAME,
    version=VERSION_NUM,
    platforms="Any",
    url="https://github.com/modelscope/FunASR.git",
    author="Speech Lab of DAMO Academy, Alibaba Group",
    author_email="funasr@list.alibaba-inc.com",
    description="FunASR: A Fundamental End-to-End Speech Recognition Toolkit",
    license="MIT",
    license_files=["LICENSE"],
    long_description=get_readme(),
    long_description_content_type="text/markdown",
    include_package_data=True,
    install_requires=[
        "librosa",
        # NumPy 2 requires Python 3.9+. ORT 1.18.1 pins NumPy 1.x, and 1.19 supports both.
        "onnxruntime>=1.7.0; python_version < '3.9'",
        "onnxruntime>=1.18.1; python_version >= '3.9'",
        "scipy",
        "numpy<3",
        "kaldi-native-fbank",
        "PyYAML>=5.1.2",
        "jieba",
        "sentencepiece",
    ],
    packages=[MODULE_NAME, f"{MODULE_NAME}.utils"],
    keywords=["funasr,asr"],
    classifiers=[
        "Programming Language :: Python :: 3.6",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)

