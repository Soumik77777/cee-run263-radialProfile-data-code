# Directory Structure

- `data/`
- `interpolated_radius_data/`
- `mass_frac_profiling.py`
- `plot_profile_kippenhahn.py`

## `data/`

This folder contains angle-averaged radial profiles of various quantities. It includes:

1. **Cumulative gas mass:** AGB core and envelope center-of-mass (CM) frames. All grids use a logarithmic scale.
2. **Density:** Lab, AGB core, particle CM, and envelope CM frames. All grids use a logarithmic scale. The envelope CM data represents only the envelope density ((\rho > 10^{-9}) cgs). However, this restriction does not affect the cumulative gas mass or mass fraction plots.
3. **Radial velocity and radial Mach number:** Gas quantities in the AGB core frame.
4. **Normalised binding energy:** AGB core and envelope CM frames, using both logarithmically and linearly spaced grids.

### Data columns

**Cumulative mass files:**

- `frame`: Frame number.
- `outer radius (cm)`: Outer radius of the spherical region.
- `gas mass (g)`: Total gas mass enclosed within a sphere of the specified outer radius, centred at the origin of the corresponding reference frame.

**All other files:**

- `frame`: Frame number.
- `inner radius (cm)`: Inner radius of the spherical grid.
- `outer radius (cm)`: Outer radius of the spherical grid.
- `sum of quantity`: Sum of the quantity within the spherical grid.
- `volume`: Volume of the spherical grid.
- `average of quantity`: Average value of the quantity within the spherical grid.

## `interpolated_radius_data/`

This folder contains the interpolated radius for each frame corresponding to specified gas mass fractions.

The mass fractions are calculated by normalising the enclosed gas mass using the initial mass of the envelope and the AGB core.

The files are stored in `.pkl` format, which directly serialises Python dictionaries.

## `mass_frac_profiling.py`

This script generates and saves the interpolated radius data separately. This avoids repeating the interpolation process every time the Kippenhahn diagrams are plotted, reducing plotting time.

### Inputs and configuration

```python
reference_center = ReferenceCenter.ENV_CM or ReferenceCenter.CORE

normalisation_quantity = NormalisationQuantity.ENV_INIT
# Normalise using the initial envelope mass.

include_AGB_mass = True
# Set to True to include the AGB mass in the normalisation.

ref_frame = 800
# Reference frame. Choose a frame containing all the desired grid radii.

only_complete_data = True
# Keep True. Set to False if the data contains incomplete frames.

plot_cumsum = True
# Set to True to test the cumulative mass or mass fraction by plotting.

save_cumsum = False
# Set to True to save the cumulative mass files.

interpolate_mass_fraction = False
# Set to True to calculate the actual radius corresponding to each desired mass fraction.

if interpolate_mass_fraction:

    mass_fraction_values = [
        0.1, 0.15, 0.2, 0.3, 0.31, 0.33, 0.4,
        0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0
    ]

    interp_fit_method = "pchip"
    # Interpolation method: "pchip" or "cubic" (SciPy).

    test_interpolation = False
    # Set to True to test the interpolation.

    test_frame = 1
    test_frac = 0.9

    plot_interpolated_radius = True
    # Plot the interpolated radius as a function of frame
    # for each mass fraction (Kippenhahn-like diagram).

    plot_interpolated_radius_2 = False
    # Plot the original data alongside the interpolation.

    if plot_interpolated_radius_2:
        sample_frame_indices = [0, 100, 500, 1000, 1288]

    save_interpolated_data = False
    # Set to True to save the interpolated radius dictionaries in PKL format.

    save_interpolated_data_filename = (
        f"/media/soumik/storage/CEE/analysis_263/calc_values/radial_profile/interpolated_radius/"
        f"run_263_interpolated_radius_for_mass_fraction_{reference_center.value}_frame_normalised_with_{normalisation_quantity.value}_AGB_{include_AGB_mass}.pkl"
    )
```

## `plot_profile_kippenhahn.py`

This script generates Kippenhahn diagrams from the radial profile data.

### Inputs and configuration

```python
folder = ""       # Directory containing the data file.
filename = ""     # Name of the data file.

plot_empty_frames = True
# Set to True to include blank frames in the plot.

if plot_empty_frames == False:
    plot_incomplete_frames = True
    # Set to True to include partially complete frames.

ref_frame = 1200
# Reference frame used to determine shell boundaries.
# Some frames may have different grid boundaries. This is generally
# not an issue for the AGB core or envelope CM frames, but was necessary
# for some lab-frame calculations.

rmin = 1e11       # Minimum radius in cm.
rmax = 4e13       # Maximum radius in cm.
                  # Other possible values: 8e13, 4e13, 1e13, 5e12.

tmin = None       # Minimum time in days. Options: None, 50, 70.
tmax = None       # Maximum time in days.

log_radius = True
# Set to True to use a logarithmic radius axis.

solar_radius = True
# Set to True to express the radius axis in solar radii.

plot_primary = False    # Show the primary core.
plot_companion = True   # Show the secondary core.
plot_com = False        # Show the centre of mass of the cores.
plot_envCM = False      # Show the envelope centre of mass.
plot_gasCM = False      # Show the centre of mass of all gas.
plot_systemCM = False   # Show the centre of mass of the entire system.

plot_contours = False
# Set to True to plot contour lines.

contour_levels = [[0]]
# Example: [[0], [1, 2]] plots the 0 contour and the 1 and 2 contours
# using different colours/styles.

contour_colors = ['yellow']
# Example: ['yellow', 'red'] plots the 0 contour in yellow and
# both the 1 and 2 contours in red.

plot_mass_frac_lines = True
# Set to True to plot mass fraction lines.

mass_frac_normalisation = "env_init"
# Options: "env_init", "env_mass", "all_gas_mass".

mass_frac_norm_include_AGB = True

mass_frac_list = [0.4, 0.6, 0.8, 0.95, 1.0]

save_plot = True
# Set to True to save the plot. The plot is displayed only when False.

if save_plot:
    save_folder = "/media/soumik/storage/CEE/analysis_263/py_plots/radial_profile/"
    save_fname = "normalised_binding_energy_volume_averaged_AGB_frame_01.png"
```
