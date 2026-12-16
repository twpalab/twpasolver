Welcome to twpasolver's documentation!
======================================

``twpasolver`` simulates traveling-wave parametric amplifiers (TWPAs): circuit models of the line, linear response, phase matching, and gain from coupled mode equations (CMEs).

.. note:: The cells of the line can be any linear circuit with nonlinear inductive elements (kinetic inductances,
   Josephson junctions, SNAILs, generic dipoles) in series or in shunt; see :doc:`nonlinear_elements`. The package
   cells and the validated references are those of **kinetic-inductance TWPAs (KI-TWPAs)**; junction and SNAIL
   lines are not yet checked against harmonic balance.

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
   nonlinear_elements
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
