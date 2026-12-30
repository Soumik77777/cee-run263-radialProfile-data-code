import os
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm, TwoSlopeNorm

## Parameters and Options
folder = "/media/soumik/storage/CEE/analysis_263/calc_values/radial_profile/"
# filename = "run_263_density_volume_averaged_lab_frame_log_gridded_N_50.txt"
# filename = "run_263_density_volume_averaged_AGB_frame_log_gridded_N_50.txt"
# filename = "run_263_gas_radial_velocity_volume_averaged_AGB_frame_log_gridded_N_50.txt"
# filename = "run_263_Mach_gas_radial_volume_averaged_AGB_frame_log_gridded_N_50.txt"
# filename = "run_263_absolute_Mach_gas_radial_orbital_plane_averaged_AGB_frame_log_gridded_N_50.txt"
# filename = "run_263_Mach_gas_azimuthal_orbital_plane_averaged_AGB_frame_log_gridded_N_50.txt"
# filename = "run_263_gas_radial_velocity_volume_averaged_envCM_frame_log_gridded_N_50.txt"
# filename = "run_263_envelope_density_volume_averaged_envCM_frame_log_gridded_N_50.txt"
# filename = "run_263_gas_radial_over_escape_velocity_volume_averaged_envCM_frame_log_gridded_N_50.txt"
# filename = "run_263_density_volume_averaged_pCM_frame_log_gridded_N_50.txt"
# filename = "run_263_gas_azimuthal_over_keplarian_velocity_orbital_plane_averaged_envCM_frame_log_gridded_N_50.txt"
# filename = "run_263_gas_azimuthal_over_keplarian_velocity_orbital_plane_averaged_pCM_frame_log_gridded_N_50.txt"
# filename = "run_263_density_orbital_plane_averaged_envCM_frame_log_gridded_N_25.txt"
# filename = "run_263_bound_gas_density_orbital_plane_averaged_envCM_frame_log_gridded_N_25.txt"
# filename = "run_263_unbound_gas_density_orbital_plane_averaged_envCM_frame_log_gridded_N_25.txt"
# filename = "run_263_normalised_binding_energy_orbital_plane_averaged_envCM_frame_log_gridded_N_50_Rmin_5e11.txt"
# filename = "run_263_normalised_binding_energy_volume_averaged_envCM_frame_log_gridded_N_25_Rmin_1e11.txt"
# filename = "run_263_normalised_binding_energy_volume_averaged_envCM_frame_log_gridded_N_50_Rmin_1e11.txt"
# filename = "run_263_normalised_binding_energy_volume_averaged_envCM_frame_linear_gridded_N_50_Rmin_1e11.txt"
filename = "run_263_normalised_binding_energy_volume_averaged_AGB_frame_log_gridded_N_50_Rmin_1e11.txt"
# filename = "run_263_normalised_binding_energy_volume_averaged_AGB_frame_linear_gridded_N_50_Rmin_1e11.txt"

plot_empty_frames = True               # True includes blank frames in the plot
if plot_empty_frames == False:
    plot_incomplete_frames = True      # True includes partially complete frames

ref_frame = 1200                       # This will be a refernce for shell boundaries since some frames might differ

rmin = 1e11     # cm
rmax = 4e13     # cm   # 8e13, 4e13, 1e13, 5e12

tmin = None     # days  # None, 50, 70
tmax = None     # days  # None


log_radius = True
if not log_radius:
    rmin = 0        # cm

solar_radius = True

plot_primary = False
plot_companion = True
plot_com = False
plot_envCM = False
plot_gasCM = False
plot_systemCM = False

plot_contours = False
contour_levels = [[0]]
contour_colors = ['yellow']

plot_mass_frac_lines = True
mass_frac_normalisation = "env_init"        # "env_init", "env_mass", "all_gas_mass"
mass_frac_norm_include_AGB = True
mass_frac_list = [0.4, 0.6, 0.8, 0.95, 1.0]
# mass_frac_list = [0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]
# mass_frac_list = [0.01, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]

save_plot = True
if save_plot:
    save_folder = "/media/soumik/storage/CEE/analysis_263/py_plots/radial_profile/"
    save_fname = "normalised_binding_energy_volume_averaged_AGB_frame_01.png"

    if os.path.exists(save_folder + save_fname):
        base, ext = os.path.splitext(save_fname)
        save_fname = f"{base}_{round(time.time())}{ext}"

## ----------------------------------------------------------------------------------

if "density" in filename:
    vmin=1e-9       # 1e-9, 1e-12
    vmax=1e-4       # 1e-3, 1e-4, 1e-7
elif "gas_radial_velocity" in filename:
    vmin=-1e6       # -1e6
    vmax= 1e6       # 1e6
    linthreshold = 1e6
elif "Mach_gas_radial" in filename and "absolute" not in filename:
    vmin=-1       # 
    vmax= 1       # 
    linthreshold = 0.1
elif "absolute_Mach_gas_radial" in filename:
    vmin= 0       # 
    vmax= 2       #
    vcenter = 1
elif "Mach_gas_azimuthal" in filename and "absolute" not in filename:
    vmin= -0.5       # 
    vmax= 1.5       #
    vcenter = 0.5
elif "gas_radial_over_escape_velocity" in filename:
    vmin = -10
    vmax = 10
    linthreshold = 0.5
    vcenter = 1
elif "gas_azimuthal_over_keplarian_velocity" in filename:
    vmin = -10
    vmax = 10
    linthreshold = 0.5
    vcenter = 1
elif "normalised_binding_energy" in filename:
    vmin = -1
    vmax = 1
    vcenter = 0



## -----------------------------------------------------
## Constants
frame_range = list(range(0, 1292))
s_tframe= 2e4       # seconds per frame
s_d= 24*3600        # seconds per day
frame_to_day = s_tframe/s_d
cm_Rsun= 6.957e10
cm_Lbox= 8e13
p1_init = cm_Lbox/2


## Load data
def load_position_data_dict():
    position_folder = "/media/soumik/storage/CEE/analysis_263/calc_values/position/"
    p1_fn = "run_263_particle_1_all_frames.txt"
    p2_fn = "run_263_particle_2_all_frames.txt"
    env_fn = "run_263_envelope_CM_1.txt"
    gas_fn = "run_263_all_gas_CM_1.txt"
    system_fn = "run_263_system_CM_1.txt"

    p1_data = np.loadtxt(position_folder+p1_fn, skiprows=1)
    p2_data = np.loadtxt(position_folder+p2_fn, skiprows=1)
    env_data = np.loadtxt(position_folder+env_fn, skiprows=1)
    gas_data = np.loadtxt(position_folder+gas_fn, skiprows=1)
    system_data = np.loadtxt(position_folder+system_fn, skiprows=1)

    p1_dict = {int(row[0]): row[1:4] for row in p1_data}
    p2_dict = {int(row[0]): row[1:4] for row in p2_data}
    env_dict = {int(row[0]): row[2:5] for row in env_data}
    gas_dict = {int(row[0]): row[2:5] for row in gas_data}
    system_dict = {int(row[0]): row[2:5] for row in system_data}

    pos_data_dict = {}
    for frame in frame_range:
        p1 = p1_dict.get(frame, None)
        p2 = p2_dict.get(frame, None)
        env_CM = env_dict.get(frame, None)
        gas_CM = gas_dict.get(frame, None)
        system_CM = system_dict.get(frame, None)

        if all(x is not None for x in (p1, p2, env_CM, gas_CM, system_CM)):
            pCM = (p1 + p2) / 2
            separation = np.linalg.norm(p2 - p1)
            separation_xy = np.linalg.norm(p2[:2] - p1[:2])

            p1_dist_pCM = separation/2

            p1_dist_p1init = np.sqrt((p1[0] - p1_init)**2 + (p1[1] - p1_init)**2 + (p1[2] - p1_init)**2)
            p2_dist_p1init = np.sqrt((p2[0] - p1_init)**2 + (p2[1] - p1_init)**2 + (p2[2] - p1_init)**2)
            pCM_dist_p1init = (p1_dist_p1init + p2_dist_p1init)/2
        
            envCM_dist_p1init = np.sqrt((env_CM[0] - p1_init)**2 + (env_CM[1] - p1_init)**2 + (env_CM[2] - p1_init)**2)
            gasCM_dist_p1init = np.sqrt((gas_CM[0] - p1_init)**2 + (gas_CM[1] - p1_init)**2 + (gas_CM[2] - p1_init)**2)
            systemCM_dist_p1init = np.sqrt((system_CM[0] - p1_init)**2 + (system_CM[1] - p1_init)**2 + (system_CM[2] - p1_init)**2)
            envCM_dist_p1 = np.linalg.norm(env_CM - p1)
            gasCM_dist_p1 = np.linalg.norm(gas_CM - p1)
            systemCM_dist_p1 = np.linalg.norm(system_CM - p1)
            envCM_dist_p2 = np.linalg.norm(env_CM - p2)

        else:
            pCM = None
            separation = None
            separation_xy = None

            p1_dist_pCM = None

            p1_dist_p1init = None
            p2_dist_p1init = None
            pCM_dist_p1init = None

            envCM_dist_p1init, envCM_dist_p1 = None, None
            gasCM_dist_p1init, gasCM_dist_p1 = None, None
            systemCM_dist_p1init, systemCM_dist_p1 = None, None
            envCM_dist_p2 = None

        pos_data_dict[frame] = {
            'd_time': frame * s_tframe / s_d,
            'p1': p1,
            'p2': p2,
            'pCM': pCM,
            'separation': separation,
            'separation_xy': separation_xy,
            'p1_pCM': p1_dist_pCM,
            'p1_p1init': p1_dist_p1init,
            'p2_p1init': p2_dist_p1init,
            'pCM_p1init': pCM_dist_p1init,
            'envelope_CM': env_CM,
            'envCM_p1init': envCM_dist_p1init,
            'envCM_p1': envCM_dist_p1,
            'envCM_p2': envCM_dist_p2,
            'gas_CM': gas_CM,
            'gasCM_p1init': gasCM_dist_p1init,
            'gasCM_p1': gasCM_dist_p1,
            'system_CM': system_CM,
            'systemCM_p1init': systemCM_dist_p1init,
            'systemCM_p1': systemCM_dist_p1,
        }
    
    return pos_data_dict


def load_gas_mass_frac_dict(rad_prof_filename= filename):
    data_folder = "/media/soumik/storage/CEE/analysis_263/calc_values/radial_profile/interpolated_radius/"
    if plot_mass_frac_lines == False:
        return None
    else:
        if any(x in rad_prof_filename for x in ["AGB", "core"]):
            ref_frame_center = "core"
        elif any(x in rad_prof_filename for x in ["envCM"]):
            ref_frame_center = "envCM"
        else:
            print("Mass fraction file not available for specified frame of reference.")
            return None
        
        mass_frac_file = f"{data_folder}run_263_interpolated_radius_for_mass_fraction_{ref_frame_center}_frame_normalised_with_{mass_frac_normalisation}_AGB_{mass_frac_norm_include_AGB}.pkl"

    if os.path.exists(mass_frac_file):
        with open(mass_frac_file, "rb") as f:
            interpolation_data_dict = pickle.load(f)

        return interpolation_data_dict
    
    else:
        print("File for specified mass fraction lines does not exist.")
        return None


### --------------------------------------------------------------

def build_reference_grid(frames, r_in, r_out, ref_frame):
    # Extracts the shell boundaries from the reference frame.

    mask = (frames == ref_frame)
    if not np.any(mask):
        raise ValueError(f"Reference frame {ref_frame} not found in data.")

    rin_ref = r_in[mask]
    rout_ref = r_out[mask]

    # Sort by radius just in case
    order = np.argsort(rin_ref)
    rin_ref = rin_ref[order]
    rout_ref = rout_ref[order]

    # Build edges: [r0_in, r0_out, r1_out, r2_out, ...]
    ref_edges = np.empty(len(rin_ref) + 1, dtype=float)
    ref_edges[0] = rin_ref[0]
    ref_edges[1:] = rout_ref

    ref_centers = 0.5 * (ref_edges[:-1] + ref_edges[1:])
    return ref_edges, ref_centers


def rebin_frame_to_reference(rin_f, rout_f, val_f, ref_edges, tol=1):
    """
    Takes one frame's shell data (possibly merged bins) and expands it onto
    the reference grid by repeating the value over all covered reference bins.
    """
    M = len(ref_edges) - 1
    out_vals = np.full(M, np.nan, dtype=float)

    # sort bins by inner radius
    order = np.argsort(rin_f)
    rin_f = rin_f[order]
    rout_f = rout_f[order]
    val_f = val_f[order]

    for a, b, v in zip(rin_f, rout_f, val_f):
        # find reference bins near the interval [a,b]
        left  = np.searchsorted(ref_edges, a - tol, side="right") - 1
        right = np.searchsorted(ref_edges, b + tol, side="left") - 1

        left = max(left, 0)
        right = min(right, M - 1)

        # Fill all reference bins that overlap [a,b]
        for j in range(left, right + 1):
            ra = ref_edges[j]
            rb = ref_edges[j + 1]
            if (rb > a + tol) and (ra < b - tol):
                out_vals[j] = v

    return out_vals


def frame_matches_reference(rin_f, rout_f, ref_edges, tol=1):
    """Returns True if a frame's shell boundaries match the reference grid."""
    M = len(ref_edges) - 1
    order = np.argsort(rin_f)
    rin_f, rout_f = rin_f[order], rout_f[order]
    
    if len(rin_f) != M:
        return False
    
    return (np.allclose(rin_f, ref_edges[:-1], atol=tol) and 
            np.allclose(rout_f, ref_edges[1:], atol=tol))


def build_time_radius_matrix(frames, r_in, r_out, val, ref_frame, only_complete_data=False):
    ref_edges, ref_centers = build_reference_grid(frames, r_in, r_out, ref_frame)

    unique_frames = np.unique(frames)
    unique_frames.sort()

    if only_complete_data:
        matching = []
        for f in unique_frames:
            mask = (frames == f)
            if frame_matches_reference(r_in[mask], r_out[mask], ref_edges):
                matching.append(f)
        unique_frames = np.array(matching)

    M = len(ref_edges) - 1
    Z = np.full((len(unique_frames), M), np.nan, dtype=float)

    for i, f in enumerate(unique_frames):
        mask = (frames == f)
        Z[i] = rebin_frame_to_reference(r_in[mask], r_out[mask], val[mask], ref_edges)

    return unique_frames, ref_edges, ref_centers, Z



def plot_kippenhahn(frames, ref_edges, Z,
                            frame_to_time=1.0,
                            rmin=rmin, rmax=rmax,
                            vmin=vmin, vmax=vmax,
                            log_radius=log_radius,
                            pos_data_dict=load_position_data_dict(),
                            mass_frac_data_dict=load_gas_mass_frac_dict(),
                    ):
    print("Plotting")

    t = frames * frame_to_time
    if solar_radius:
        ref_edges = ref_edges/cm_Rsun
        rmin = rmin/cm_Rsun
        rmax = rmax/cm_Rsun

    # time edges for pcolormesh
    if len(t) > 1:
        dt = np.diff(t)
        t_edges = np.concatenate([[t[0] - dt[0]/2],
                                  0.5*(t[:-1] + t[1:]),
                                  [t[-1] + dt[-1]/2]])
    else:
        t_edges = np.array([t[0] - 0.5, t[0] + 0.5], dtype=float)

    # grid centers for contouring
    ref_centers = 0.5 * (ref_edges[:-1] + ref_edges[1:])
    
    # Plotting
    plt.figure(figsize=(16, 8))
    plt.xlim(t_edges[0], t_edges[-1])

    if "density" in filename:
        cmap = plt.get_cmap("inferno").copy()
        cmap.set_bad(color="grey")
        Z_masked = np.ma.masked_less_equal(Z, 0)

        mesh = plt.pcolormesh(
            t_edges, ref_edges, Z_masked.T, shading="auto",
            norm=LogNorm(vmin=vmin, vmax=vmax),
            cmap=cmap,
            # cmap="tab20c",
        )
    
    elif "gas_radial_velocity" in filename:
        mesh = plt.pcolormesh(
            t_edges, ref_edges, Z.T, shading="auto",
            norm=SymLogNorm(linthresh=linthreshold, vmin=vmin, vmax=vmax),
            cmap="seismic"
        )
    
    elif "Mach_gas_radial" in filename and "absolute" not in filename:
        mesh = plt.pcolormesh(
            t_edges, ref_edges, Z.T, shading="auto",
            norm=SymLogNorm(linthresh=linthreshold, vmin=vmin, vmax=vmax),
            # norm=
            cmap="seismic"
        )

    elif "absolute_Mach_gas_radial" in filename:
        mesh = plt.pcolormesh(
            t_edges, ref_edges, Z.T, shading="auto",
            norm=TwoSlopeNorm(vmin=vmin, vmax=vmax, vcenter=vcenter),
            cmap="seismic"
        )

    elif "Mach_gas_azimuthal" in filename and "absolute" not in filename:
        mesh = plt.pcolormesh(
            t_edges, ref_edges, Z.T, shading="auto",
            # norm=SymLogNorm(linthresh=linthreshold, vmin=vmin, vmax=vmax),
            norm=TwoSlopeNorm(vmin=vmin, vmax=vmax, vcenter=vcenter),
            cmap="YlGnBu"
        )

    elif "gas_radial_over_escape_velocity" in filename:
        mesh = plt.pcolormesh(
            t_edges, ref_edges, Z.T, shading="auto",
            norm=TwoSlopeNorm(vmin=-3, vmax=3, vcenter=1),
            # norm=SymLogNorm(linthresh=linthreshold, vmin=vmin, vmax=vmax),
            cmap="seismic"
        )

    elif "gas_azimuthal_over_keplarian_velocity" in filename:
        mesh = plt.pcolormesh(
            t_edges, ref_edges, Z.T, shading="auto",
            norm=TwoSlopeNorm(vmin=0, vmax=2, vcenter=1),
            # norm=SymLogNorm(linthresh=linthreshold, vmin=vmin, vmax=vmax),
            cmap="seismic"
        )

    elif "normalised_binding_energy" in filename:
        mesh = plt.pcolormesh(
            t_edges, ref_edges, Z.T, shading="auto",
            norm=TwoSlopeNorm(vmin=vmin, vmax=vmax, vcenter=vcenter),
            cmap="seismic"
        )

    
    ## Contouring
    if plot_contours:
        for ctr in range(len(contour_levels)):
            cs = plt.contour(t, ref_centers, Z.T, levels=contour_levels[ctr], colors=contour_colors[ctr], linewidths=2)
            plt.clabel(cs, fmt="%g", fontsize=16)
    

    
    ## Plotting lines
    if plot_com or plot_primary or plot_companion or plot_envCM or plot_gasCM:
        d_time = np.array([v['d_time'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        p1_lab = np.array([v['p1_p1init'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        p2_lab = np.array([v['p2_p1init'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        p2_AGB = np.array([v['separation'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        pCM_lab = np.array([v['pCM_p1init'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        pCM_AGB = np.array([v['separation']/2 for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        pCM_p2 = np.array([v['separation']/2 for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        envCM_lab = np.array([v['envCM_p1init'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        envCM_AGB = np.array([v['envCM_p1'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        envCM_p2 = np.array([v['envCM_p2'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        gasCM_lab = np.array([v['gasCM_p1init'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        gasCM_AGB = np.array([v['gasCM_p1'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        systemCM_lab = np.array([v['systemCM_p1init'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])
        systemCM_AGB = np.array([v['systemCM_p1'] for v in pos_data_dict.values() if all(val is not None for val in v.values())])

        if plot_primary:
            if "lab" in filename:
                p1r = p1_lab / cm_Rsun if solar_radius else p1_lab
                plt.plot(d_time, p1r, lw=2, ls="solid", color="cyan", label="Distance between core and center of lab frame")

            if "envCM" in filename:
                p1envCM = envCM_AGB / cm_Rsun if solar_radius else envCM_AGB                
                plt.plot(d_time, p1envCM, lw=2, ls="solid", color="lime", label= "AGB Core")
            
            if "pCM" in filename:
                p1pCM = pCM_AGB / cm_Rsun if solar_radius else pCM_AGB
                plt.plot(d_time, p1pCM, lw=2, ls='solid', color='cyan', label= "AGB Core")


        if plot_companion:
            if "lab" in filename:
                p2r = p2_lab / cm_Rsun if solar_radius else p2_lab
                plt.plot(d_time, p2r, lw=2, ls="solid", color="k", label="Distance between companion and center of lab frame")

            if "AGB" in filename:
                p12 = p2_AGB / cm_Rsun if solar_radius else p2_AGB
                if "density" in filename:
                    color_comp, ls_comp = 'k', 'solid'
                elif "gas_radial_velocity" in filename:
                    color_comp, ls_comp = 'cyan', 'solid'
                elif "Mach_gas_radial" in filename and "absolute" not in filename:
                    color_comp, ls_comp = 'lime', 'solid'
                elif "absolute_Mach_gas_radial" in filename:
                    color_comp, ls_comp = 'k', 'solid'
                elif "Mach_gas_azimuthal" in filename and "absolute" not in filename:
                    color_comp, ls_comp = 'k', 'solid'
                elif "gas_radial_over_escape_velocity" in filename:
                    color_comp, ls_comp = 'k', 'solid'
                elif "normalised_binding_energy" in filename:
                    color_comp, ls_comp = 'k', 'solid'
                
                plt.plot(d_time, p12, lw=2, ls=ls_comp, color=color_comp, label="Companion / Separation")
            
            if "envCM" in filename:
                p2envCM = envCM_p2 / cm_Rsun if solar_radius else envCM_p2
                if "density" in filename:
                    color_comp, ls_comp = 'k', 'solid'
                elif "gas_radial_over_escape_velocity" in filename:
                    color_comp, ls_comp = 'k', 'solid'
                elif "gas_azimuthal_over_keplarian_velocity" in filename:
                    color_comp, ls_comp = 'k', 'solid'
                elif "normalised_binding_energy" in filename:
                    color_comp, ls_comp = 'k', 'solid'

                
                plt.plot(d_time, p2envCM, lw=2, ls=ls_comp, color=color_comp, label= "Companion")
            
            if "pCM" in filename:
                p2pCM = pCM_p2 / cm_Rsun if solar_radius else pCM_p2
                plt.plot(d_time, p2pCM, lw=2, ls='dotted', color='k', label= "Companion")

                

        if plot_com:
            if "lab" in filename:
                pCMr = pCM_lab / cm_Rsun if solar_radius else pCM_lab
                plt.plot(d_time, pCMr, lw=2, ls="solid", color="cyan", label="Distance between pCM and center of lab frame")

            if "AGB" in filename:
                p1CM = pCM_AGB / cm_Rsun if solar_radius else pCM_AGB
                plt.plot(d_time, p1CM, lw=2, ls="solid", color="cyan", label="Distance between pCM and AGB")
        
        if plot_envCM:
            if "lab" in filename:
                penvCMr = envCM_lab / cm_Rsun if solar_radius else envCM_lab
                plt.plot(d_time, penvCMr, lw=2, ls="solid", color="lime", label="Envelope CM")

            if "AGB" in filename:
                p1envCM = envCM_AGB / cm_Rsun if solar_radius else envCM_AGB
                plt.plot(d_time, p1envCM, lw=2, ls="solid", color="lime", label="Envelope CM")
             
        if plot_gasCM:
            if "lab" in filename:
                pgasCMr = gasCM_lab / cm_Rsun if solar_radius else gasCM_lab
                plt.plot(d_time, pgasCMr, lw=2, ls="dashed", color="k", label="Gas CM")

            if "AGB" in filename:
                p1gasCM = gasCM_AGB / cm_Rsun if solar_radius else gasCM_AGB
                plt.plot(d_time, p1gasCM, lw=2, ls="dashed", color="k", label="Gas CM")

        if plot_systemCM:
            if "lab" in filename:
                psysCMr = systemCM_lab / cm_Rsun if solar_radius else systemCM_lab
                plt.plot(d_time, psysCMr, lw=2, ls="solid", color="green", label="System CM")

            if "AGB" in filename:
                p1sysCM = systemCM_AGB / cm_Rsun if solar_radius else systemCM_AGB
                plt.plot(d_time, p1sysCM, lw=2, ls="solid", color="green", label="System CM")


        plt.legend(fontsize=20)

    if plot_mass_frac_lines:
        if "density" in filename:
            ls_cmf, color_cmf, color_cmf_label = 'solid', 'cyan', 'k'
        elif "gas_radial_velocity" in filename and "absolute" not in filename:
            ls_cmf, color_cmf, color_cmf_label = 'solid', 'k', 'k'
        elif "Mach_gas_radial" in filename and "absolute" not in filename:
            ls_cmf, color_cmf, color_cmf_label = 'solid', 'k', 'k'
        elif "absolute_Mach_gas_radial" in filename:
            ls_cmf, color_cmf, color_cmf_label = 'solid', 'k', 'k'
        elif "gas_radial_over_escape_velocity" in filename:
            ls_cmf, color_cmf, color_cmf_label = 'solid', 'k', 'k'
        elif "normalised_binding_energy" in filename:
            ls_cmf, color_cmf, color_cmf_label = 'solid', 'yellow', 'yellow'
        else:
            ls_cmf, color_cmf, color_cmf_label = 'solid', 'k', 'k'
        
        mass_frac_normalisation = "env_init"        # "env_init", "env_mass", "all_gas_mass"
        if mass_frac_normalisation == "env_init":
            norm_label = "init. env. mass"
        elif mass_frac_normalisation == "env_mass":
            norm_label = "env. mass (t)"
        elif mass_frac_normalisation == "all_gas_mass":
            norm_label = "all gas mass (t)"
        
        if mass_frac_norm_include_AGB:
            norm_label += " + AGB core mass"

        for frac in mass_frac_list:
            interpolated_radii_array = np.array([mass_frac_data_dict[f][frac] if f in mass_frac_data_dict else np.nan for f in frames])
            if solar_radius:
                interpolated_radii_array = interpolated_radii_array / cm_Rsun
            plt.plot(t, interpolated_radii_array, lw=2, ls=ls_cmf, color=color_cmf)

            # Label at the first point inside the plot area
            in_plot = (~np.isnan(interpolated_radii_array)) & (interpolated_radii_array >= rmin) & (interpolated_radii_array <= rmax)
            if in_plot.any():
                plt.text(t[in_plot][0], interpolated_radii_array[in_plot][0],
                    f" {frac}", fontsize=16, color=color_cmf_label,
                    va="center", bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=1.5))
        
        plt.plot([], [], color=color_cmf, ls=ls_cmf, lw=2, label="Mass Fraction of Gas")
        plt.plot([], [], color=None, ls=None, lw=0, label=f"Norm. with {norm_label}")
        plt.legend(fontsize=20)


    plt.xlabel(r'$t\; \mathrm{[d]}$', fontsize=24)
    if solar_radius:
        plt.ylabel(r'$\mathrm{Radius}\,[\mathrm{R}_\odot]$', fontsize=24)
    else:
        plt.ylabel(r'$\mathrm{Radius}\,[cm]$', fontsize=24)
    plt.ylim(rmin, rmax)
    plt.tick_params(axis='both', which='minor', direction='out', labelsize=12, colors='k', length=3, width=1)
    plt.tick_params(axis='both', which='major', direction='out', labelsize=16, colors='k', length=5, width=1.25)

    if log_radius:
        plt.yscale("log")
    else:
        plt.yscale("linear")

    cbar = plt.colorbar(mesh, fraction=0.12, pad=0.02)
    cbar.ax.tick_params(labelsize=16)
    if "density" in filename:
        cbar.set_label(r'$\rho\,[\mathrm{g\,cm^{-3}}]$', fontsize = 24)
    elif "gas_radial_velocity" in filename:
        cbar.set_label(r'Radial Velocity$\,[\mathrm{cm\,s^{-1}}]$', fontsize = 24)
    elif "Mach_gas_radial" in filename and "absolute" not in filename:
        cbar.set_label(r'Radial Mach', fontsize = 24)
    elif "absolute_Mach_gas_radial" in filename:
        cbar.set_label(r'Absolute Radial Mach', fontsize = 24)
    elif "Mach_gas_azimuthal" in filename and "absolute" not in filename:
        cbar.set_label(r'Azimuthal Mach', fontsize = 24)
    elif "gas_radial_over_escape_velocity" in filename:
        cbar.set_label(r'$v_{\mathrm{radial}}/v_{\mathrm{escape}}$', fontsize=24)
    elif "normalised_binding_energy" in filename:
        cbar.set_label(r'Normalised Binding Energy', fontsize= 24)

    if tmin is not None:
        plt.xlim(tmin, )
    # if tmax != None:
    #     plt.xlim(, tmax)


    plt.tight_layout()
    if save_plot:
        plt.savefig(f'{save_folder}{save_fname}', dpi=300)
        print(f"Figure saved as {save_folder}{save_fname}.")
    else:
        plt.show()




# --------------------------------------
if __name__ == "__main__":
    data = np.loadtxt(folder + filename, skiprows=1)
    frames = data[:, 0].astype(int)
    r_in   = data[:, 1]
    r_out  = data[:, 2]
    val    = data[:, 5]

    all_frames = np.arange(frames.min(), frames.max() + 1)
    missing_frames = np.setdiff1d(all_frames, np.unique(frames))

    if plot_empty_frames == False and plot_incomplete_frames == False:
        only_complete_data = True
    else:
        only_complete_data = False

    unique_frames, ref_edges, ref_centers, Z = build_time_radius_matrix(
        frames, r_in, r_out, val, ref_frame, only_complete_data=only_complete_data,
    )

    Z_full = np.full((len(all_frames), Z.shape[1]), np.nan)
    Z_full[np.searchsorted(all_frames, unique_frames)] = Z

    # print("min =", np.nanmin(Z), "max =", np.nanmax(Z))

    if plot_empty_frames:
        plot_kippenhahn(all_frames, ref_edges, Z_full, frame_to_time=frame_to_day, log_radius=log_radius)
    else:
        plot_kippenhahn(unique_frames, ref_edges, Z, frame_to_time=frame_to_day, log_radius=log_radius)

