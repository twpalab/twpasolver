Welcome to twpasolver's documentation!
======================================

``twpasolver`` simulates traveling-wave parametric amplifiers (TWPAs): circuit models of the line, linear response, phase matching, and gain from coupled mode equations (CMEs).

.. note:: This release simulates **kinetic-inductance TWPAs (KI-TWPAs)**. The cells of the line can be any linear
   circuit, but the only nonlinearity is that of a kinetic inductance. Josephson-junction and SNAIL TWPAs are not
   supported yet.

.. caution:: ``twpasolver`` is in beta: the API may still change between minor versions (see the changelog in the repository).

Citing
------

If you use ``twpasolver`` in published work, please cite it through its DOI,
`10.5281/zenodo.24680845 <https://doi.org/10.5281/zenodo.24680845>`_ (all versions). The citation metadata are in
``CITATION.cff`` in the repository.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   tutorials
   physics
   quantum_theory
   implementing_models

.. toctree::
    :maxdepth: 2
    :caption: Api reference

    api-reference/modules


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
