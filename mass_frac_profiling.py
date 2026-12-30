import os
import time
import pickle
from enum import Enum, auto
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d, UnivariateSpline, PchipInterpolator

from plot_profile_Kippenhahn import load_position_data_dict, build_time_radius_matrix

class ReferenceCenter(Enum):
    LAB = "lab"
    CORE = "core"       # AGB core frame
    ENV_CM = "envCM"
    P_CM = "pCM"

class NormalisationQuantity(Enum):
    ENV_INIT = "env_init"
    ENV_MASS = "env_mass"
    ALL_GAS_MASS = "all_gas_mass"


## ------------------------------------------------

## Input options
reference_center = ReferenceCenter.ENV_CM
normalisation_quantity = NormalisationQuantity.ENV_INIT
include_AGB_mass = True             ## This should be false when saving the cumulative mass 

ref_frame = 800
only_complete_data = True

## Output options

# -- cumulative mass / mass fraction plot --
plot_cumsum = True
if plot_cumsum:
    plot_cumsum_xaxis = "radius"                    # frame or radius
    plot_cumsum_yaxis = "cumulative_mass_fraction"           # cumulative_mass or cumulative_mass_fraction
    rad_idx2plot = [-14, -1]                        # used when xaxis == frame
    sample_frame_indices = [0]                      # used when xaxis == radius
    fit_method = "pchip"                            # None or pchip, spline or polyfit; used when xaxis == radius

# -- save cumulative mass table --
save_cumsum = False
if save_cumsum:
    include_AGB_mass = False        ## forcing it to false because we want to save only the gas mass
    save_cumsum_filename = (
        f"/media/soumik/storage/CEE/analysis_263/calc_values/radial_profile/"
        f"run_263_cumulative_env_gas_mass_volume_summed_{reference_center.value}_frame_log_gridded_N_50.txt"
    )

# -- interpolate radius for given mass fraction --
interpolate_mass_fraction = False
if interpolate_mass_fraction:
    mass_fraction_values = [0.1, 0.15, 0.2, 0.3, 0.31, 0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    interp_fit_method = "pchip"                            # pchip, cubic

    test_interpolation = False
    test_frame = 1
    test_frac = 0.9

    plot_interpolated_radius = True            # Kippenhahn-like radius(frame) per mass fraction
    plot_interpolated_radius_2 = False          # data and interpolation
    if plot_interpolated_radius_2:
        sample_frame_indices = [0, 100, 500, 1000, 1288]

    save_interpolated_data = False
    save_interpolated_data_filename = (
        f"/media/soumik/storage/CEE/analysis_263/calc_values/radial_profile/interpolated_radius/"
        f"run_263_interpolated_radius_for_mass_fraction_{reference_center.value}_frame_normalised_with_{normalisation_quantity.value}_AGB_{include_AGB_mass}.pkl"
    )

## ------------------------------------------------

## Constants
cm_Rsun= 6.957e10	            # solar radius in cm
g_Msun= 1.989e33	            # solar mass in g
# env_mass_init = 1.25            # solar mass unit
# env_mass_init = env_mass_init * g_Msun       # gm
env_mass_init = 2.49302e33       # gm        # 2.49313e33 (sum rho>2e-9); 2.49302e33 (sum r1<122.2*g_Msun)
AGB_core_mass = 1.062e33        # gm
companion_mass = 1.062e33       # gm


## ------------------------------------------------

# Load position data
position_data_dict = load_position_data_dict()

# Load total mass
gas_mass_file = "/media/soumik/storage/CEE/analysis_263/calc_values/position/run_263_all_gas_CM_1.txt"
gas_mass_data = np.loadtxt(gas_mass_file, skiprows=1)
gas_mass_dict = {int(row[0]): row[1] for row in gas_mass_data}

env_mass_file = "/media/soumik/storage/CEE/analysis_263/calc_values/position/run_263_envelope_CM_1.txt"
env_mass_data = np.loadtxt(env_mass_file, skiprows=1)
env_mass_dict = {int(row[0]): row[1] for row in env_mass_data}

# Load density/mass profile
mass_profile_folder = "/media/soumik/storage/CEE/analysis_263/calc_values/radial_profile/"
filename_map = {
    ReferenceCenter.LAB: "run_263_density_volume_averaged_lab_frame_log_gridded_N_50.txt",
    ReferenceCenter.CORE: "run_263_density_volume_averaged_AGB_frame_log_gridded_N_50.txt",
    ReferenceCenter.ENV_CM: "run_263_envelope_density_volume_averaged_envCM_frame_log_gridded_N_50.txt",
    ReferenceCenter.P_CM: "run_263_density_volume_averaged_pCM_frame_log_gridded_N_50.txt",
}
mass_profile_filename = filename_map[reference_center]

## Load data
data = np.loadtxt(mass_profile_folder + mass_profile_filename, skiprows=1)
frames = data[:, 0].astype(int)
r_in   = data[:, 1]
r_out  = data[:, 2]
mass_interval = data[:, 3]

unique_frames, ref_edges, _, mass_grid = build_time_radius_matrix(
    frames, r_in, r_out, mass_interval, ref_frame=ref_frame, only_complete_data=only_complete_data,
)

# Cumulative mass from center to each radial edge (for each frame)
cumulative_mass = np.nancumsum(mass_grid, axis=1)

if include_AGB_mass:
    p1_dist_keyword_map = {
        ReferenceCenter.LAB: "p1_p1init",
        ReferenceCenter.CORE: "",           # 0, but no keyword available
        ReferenceCenter.ENV_CM: "envCM_p1",
        ReferenceCenter.P_CM: "p1_pCM",
    }
    AGB_in_grid = np.zeros_like(cumulative_mass)
    for i, f in enumerate(unique_frames):
        if reference_center == ReferenceCenter.CORE:
            agb_pos = 0
        else:
            agb_pos = position_data_dict[f][p1_dist_keyword_map[reference_center]]
        AGB_in_grid[i, :] = (ref_edges[1:] > agb_pos).astype(float)
    cumulative_mass = cumulative_mass + AGB_in_grid * AGB_core_mass        


if normalisation_quantity == NormalisationQuantity.ENV_INIT:
    norm = env_mass_init

elif normalisation_quantity == NormalisationQuantity.ENV_MASS:
    norm = np.array([env_mass_dict.get(f, np.nan) for f in unique_frames])
    norm = norm[:, np.newaxis]

elif normalisation_quantity == NormalisationQuantity.ALL_GAS_MASS:
    norm = np.array([gas_mass_dict.get(f, np.nan) for f in unique_frames])
    norm = norm[:, np.newaxis]

if include_AGB_mass:
    norm += AGB_core_mass


cumulative_mass_fraction = cumulative_mass / norm


## ------------------------------------------------
## Output: cumulative mass / mass fraction plot

if plot_cumsum:
    fig, ax = plt.subplots(figsize=(10, 6))

    if plot_cumsum_yaxis == "cumulative_mass":
        y_full = cumulative_mass
    elif plot_cumsum_yaxis == "cumulative_mass_fraction":
        y_full = cumulative_mass_fraction
    else:
        y_full = None

    if plot_cumsum_xaxis == "frame":
        for idx in rad_idx2plot:
            r_label = ref_edges[idx] / cm_Rsun
            ax.plot(unique_frames, y_full[:, idx], label=f"r = {r_label:.1f} R☉")
        ax.set_xlabel("Frame", fontsize=14)
        ax.set_ylabel(plot_cumsum_yaxis, fontsize=14)

    elif plot_cumsum_xaxis == "radius":
        x_edges = ref_edges[1:]
        for idx in sample_frame_indices:
            y_row = y_full[idx, :]
            color = ax.plot(x_edges, y_row, marker='o', markersize=3, ls='',
                             label=f"frame {unique_frames[idx]}")[0].get_color()

            if fit_method != None:
                x_pred = np.logspace(np.log10(x_edges[0]), np.log10(x_edges[-1]), 100)
                if fit_method == "spline":
                    fit_func = UnivariateSpline(x_edges, y_row, k=3)
                    y_pred = fit_func(x_pred)
                elif fit_method == "polyfit":
                    coeffs = np.polyfit(x_edges, y_row, deg=25)
                    y_pred = np.polyval(coeffs, x_pred)
                elif fit_method == "pchip":
                    fit_func = PchipInterpolator(x_edges, y_row)
                    y_pred = fit_func(x_pred)
                else:
                    print("Specify correct fitting method.")
                ax.plot(x_pred, y_pred, color=color, ls='dashed',
                        label=f"frame {unique_frames[idx]}, fit")

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(f"r from {reference_center.value} [cm]", fontsize=14)
        ax.set_ylabel(plot_cumsum_yaxis, fontsize=14)

    ax.legend(fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.show()


## ------------------------------------------------
## Output: save cumulative mass table

if save_cumsum:
    with open(save_cumsum_filename, 'w') as f:
        f.write('#Frame\t#outer_radius [cm]\t#cumulative_mass [g]\n')
        for fi, frame in enumerate(unique_frames):
            for ei in range(len(ref_edges) - 1):
                f.write(f'{int(frame)}\t{ref_edges[ei+1]}\t{cumulative_mass[fi, ei]}\n')

    print("Written to", save_cumsum_filename)


## ------------------------------------------------
## Output: interpolate radius for mass fraction

if interpolate_mass_fraction:
    interpolation_data_dict = {}
    interp_func_dict = {}

    for i, frame in enumerate(unique_frames):
        cmf = cumulative_mass_fraction[i, :]
        cmf_with_zero = np.concatenate([[0.0], cmf])

        if interp_fit_method == "cubic":
            interp_func = interp1d(cmf_with_zero, ref_edges, kind='cubic',
                                    bounds_error=False,
                                    fill_value=(ref_edges[0], ref_edges[-1]))
        elif interp_fit_method == "pchip":
            interp_func = PchipInterpolator(cmf_with_zero, ref_edges, extrapolate=False)

        interp_func_dict[frame] = interp_func
        interpolation_data_dict[frame] = {
            frac: float(interp_func(frac)) for frac in mass_fraction_values
        }

    if test_interpolation:
        r_interp = interpolation_data_dict[test_frame][test_frac]
        print(f"Interpolated radius for mass fraction={test_frac} at frame {test_frame}: "
              f"{r_interp:.3e} cm  |  {r_interp / cm_Rsun:.2f} Rsun")

        idx_after = np.searchsorted(ref_edges, r_interp)
        idx_before = idx_after - 1
        print(f"ref_edges[{idx_before}] = {ref_edges[idx_before]:.3e} cm  |  "
              f"{ref_edges[idx_before] / cm_Rsun:.2f} Rsun")
        print(f"ref_edges[{idx_after}]  = {ref_edges[idx_after]:.3e} cm  |  "
              f"{ref_edges[idx_after] / cm_Rsun:.2f} Rsun")

        idx_fr = np.searchsorted(unique_frames, test_frame)
        cmf_zero = np.concatenate([[0.0], cumulative_mass_fraction[idx_fr, :]])
        print(f"cmf at idx_before ({idx_before}): {cmf_zero[idx_before]:.4f}")
        print(f"cmf at idx_after  ({idx_after}):  {cmf_zero[idx_after]:.4f}")

    if plot_interpolated_radius:
        fig, ax = plt.subplots(figsize=(12, 6))
        for frac in mass_fraction_values:
            radii = np.array([interpolation_data_dict[f][frac] for f in unique_frames]) / cm_Rsun
            ax.plot(unique_frames, radii, label=f"{frac}")
        ax.set_xlabel("Frame", fontsize=14)
        ax.set_ylabel(r"Radius $[R_\odot]$", fontsize=14)
        ax.set_yscale('log')
        ax.legend(fontsize=12, title="Mass fraction")
        plt.tight_layout()
        plt.show()

    if plot_interpolated_radius_2:
        fig, ax = plt.subplots(figsize=(8, 5))

        for idx in sample_frame_indices:
            frame = unique_frames[idx]
            cmf_zero = np.concatenate([[0.0], cumulative_mass_fraction[idx, :]])
            interp_func = interp_func_dict[frame]

            frac_pred = np.linspace(cmf_zero[0], cmf_zero[-1], 200)
            r_pred = interp_func(frac_pred)

            color = ax.plot(cmf_zero, ref_edges, marker='o', markersize=3, ls='',
                             label=f"frame {frame}")[0].get_color()
            ax.plot(frac_pred, r_pred, color=color, ls='dashed',
                    label=f"frame {frame}, interpolated")

        ax.set_xlabel("Cumulative mass fraction", fontsize=14)
        ax.set_ylabel("Radius [cm]", fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, which='both', alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    if save_interpolated_data:
        fname = save_interpolated_data_filename
        if os.path.exists(fname):
            fname = fname.replace(".pkl", f"_{round(time.time())}.pkl")
        with open(fname, "wb") as f:
            pickle.dump(interpolation_data_dict, f)
        print(f"Saved dict at {fname}")