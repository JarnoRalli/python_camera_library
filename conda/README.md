# Conda Virtual Environments

If you use conda for managing Python virtual environments, first you need to install either [Miniconda](https://docs.conda.io/projects/miniconda/en/latest/) or [Anaconda](https://docs.anaconda.com/free/anaconda/install/index.html).

## 1. Environments

Following YAML configuration files for Conda environments are available:

* [3d-computer-vision.yml](./3d-computer-vision.yml)
  * **Environment name:** 3d-computer-vision
  * **Contains:** pykitti, open3d, opencv, numpy etc.

You can create a new virtual environment as follows:

```bash
conda env create -f <NAME-OF-THE-FILE>
```

Once the environment has been created, you can activate it by executing the following command:

```bash
conda activate <NAME-OF-THE-ENVIRONMENT>
```
