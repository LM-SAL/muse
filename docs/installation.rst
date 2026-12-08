.. meta::
   :description: Install muse in an isolated Python environment using Miniforge and conda. Follow the setup guide for the MUSE solar synthesis package.

.. _muse-installing:

************
Installation
************

``muse`` installs from conda-forge or from PyPI (:ref:`muse-installing-pypi`).
For other methods, see sunpy's guide (:ref:`sunpy-topic-guide-installing`).

Installing muse from conda-forge
================================

``muse`` is on conda-forge, the default channel of `miniforge <https://github.com/conda-forge/miniforge/#miniforge>`__.
To install miniforge and ``conda``, follow sunpy's walkthrough (:ref:`sunpy-tutorial-installing-miniforge`).

In a terminal (the Miniforge Prompt on Windows), create and activate a virtual environment, an isolated place to install packages, here named ``muse``, and install into it:

.. code-block:: bash

    $ conda create --name muse
    $ conda activate muse
    $ conda install -c conda-forge musepy-lmsal

The conda-forge package is named ``musepy-lmsal``, but you import it in Python as ``muse``.
Check the installation with:

.. code-block:: bash

    $ conda list musepy-lmsal

.. _muse-installing-pypi:

Installing muse from PyPI
=========================

If you manage your own Python (3.13 or later) and virtual environments, install ``muse`` from PyPI into an activated environment and check it:

.. code-block:: bash

    $ python -m pip install muse
    $ python -m pip show muse

.. _muse-installing-extras:

Optional extras
===============

``pip install "muse[<extra>]"`` adds:

* ``fiasco``: CHIANTI line lists and continua with `fiasco <https://fiasco.readthedocs.io/>`__, the default backend.
* ``chianti``: the same with ChiantiPy, which reads the database that ``XUVTOP`` points to.
* ``aia``: SDO/AIA effective areas.
* ``torch``: the Torch synthesis backend, see below.
* ``all``: all of these.

.. _muse-installing-torch:

Installing Torch (optional)
===========================

``muse`` synthesizes spectra with NumPy unless asked for the optional `PyTorch <https://pytorch.org/>`__ backend (``vdem_synthesis(..., backend="torch")``).
The right Torch build depends on your hardware (CPU-only, NVIDIA CUDA, or Apple Silicon): on Linux the generic PyPI wheel bundles the multi-gigabyte CUDA stack even without a GPU.

.. tab-set::

    .. tab-item:: conda

        conda-forge picks the right variant for your platform:

        .. code-block:: bash

            $ conda install pytorch

    .. tab-item:: pip

        Install the Torch build for your hardware from the `PyTorch install page <https://pytorch.org/get-started/locally/>`__ first; the extra then leaves it alone:

        .. code-block:: bash

            $ pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only example
            $ pip install "muse[torch]"

        On macOS and Windows ``pip install "muse[torch]"`` alone gives a CPU (and Apple Silicon ``mps``) build; the two steps are for Linux or a specific CUDA version.

    .. tab-item:: uv

        uv can detect your hardware and pick the matching build:

        .. code-block:: bash

            $ uv pip install torch --torch-backend=auto
            $ uv pip install "muse[torch]"

With ``muse`` installed, the :doc:`example gallery <generated/gallery/index>` walks through the synthesis pipeline end to end.
