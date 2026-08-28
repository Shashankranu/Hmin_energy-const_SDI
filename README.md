# Hmin_energy-const_SDI
Accompanying code for the paper "Randomness can be certified in energy-constrained semi-device-independent scenarios" ([arXiv:2608.27357v1](
https://doi.org/10.48550/arXiv.2608.27357)). The GitHub repository is organized as follows:
  
  1. **Hmin_dim-independent.py** - Computes a lower bound on the min-entropy for the energy-constrained semi-device-independent (SDI) quantum          randomness generation (QRNG) protocol with shared entanglement for different energy values, without making any dimension assumptions            about the underlying Hilbert spaces.
  2. **Hmin_qubit.py** - Computes a lower bound on the min-entropy for the energy-constrained SDI QRNG protocol with shared entanglement for           different energy values, under the assumption that the source generates qubit states.
  3. **Hmin_qutrit.py** - Computes a lower bound on the min-entropy for the energy-constrained SDI QRNG protocol with shared entanglement for          different energy values, under the assumption that the source generates qutrit states.
  4. **Icorr_dim_independent.py** - Computes an upper bound on $I_\rm{corr}$ for the energy-constrained SDI QRNG protocol with shared                  entanglement for different energy values, without making any dimension assumptions about the underlying Hilbert spaces.
  5. **Icorr_qubit.py** - Computes an upper bound on $I_\rm{corr}$ for the energy-constrained SDI QRNG protocol with shared entanglement for           different energy values, under the assumption that the source generates qubit states.
  6. **plot_data.ipynb** - Generates Fig. 2- Fig. 5 of the manuscript. 
