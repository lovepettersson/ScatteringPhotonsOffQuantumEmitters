from SimulationFunctions import *


def simulate_a_scattering_even(size_E, size_delta, E_min, E_max, delta_min, delta_max, N_scatt, delta, sigma, t):
    gamma = 1
    omegas_E = np.linspace(-E_max, E_max, size_E)
    omegas_d = np.linspace(-delta_max, delta_max, size_delta)
    _, _, gauss_one = two_dim_gaussian(omegas_E, omegas_d, sigma)
    bra, ket = non_lin_states(omegas_E, omegas_d, gamma, delta)
    psi_out = non_lin_transform(bra, ket, gauss_one, omegas_E, omegas_d, gamma, delta)
    for ix_E, E in enumerate(omegas_E):
        for ix_d, delta1 in enumerate(omegas_d):
            psi_out[ix_E][ix_d] *= dispersion(E, delta1, delta, gamma)
    psi_out = two_dim_timelens(psi_out, omegas_E, omegas_d, t, 1 / sigma)

    _, _, gauss_one = two_dim_gaussian(omegas_E, omegas_d, sigma)
    psi_lin = lin_transformation(gauss_one, omegas_E, omegas_d, gamma, delta)
    for ix_E, E in enumerate(omegas_E):
        for ix_d, delta1 in enumerate(omegas_d):
            psi_lin[ix_E][ix_d] *= dispersion(E, delta1, delta, gamma)
    psi_lin = two_dim_timelens(psi_lin, omegas_E, omegas_d, t, 1 / sigma)
    for N in range(N_scatt - 1):
        print("At scattering N = ", N)
        bra, ket = non_lin_states(omegas_E, omegas_d, gamma,
                                  delta)  # At the moment overwriting bra and ket in non_lin_transform function, hence we reintialize them. FIX THIS
        psi_out = non_lin_transform(bra, ket, psi_out, omegas_E, omegas_d, gamma, delta)
        if N != N_scatt - 2:
            for ix_E, E in enumerate(omegas_E):
                for ix_d, delta1 in enumerate(omegas_d):
                    psi_out[ix_E][ix_d] *= dispersion(E, delta1, delta, gamma)
            psi_out = two_dim_timelens(psi_out, omegas_E, omegas_d, t, 1 / sigma)

        psi_lin = lin_transformation(psi_lin, omegas_E, omegas_d, gamma, delta)
        if N != N_scatt - 2:
            for ix_E, E in enumerate(omegas_E):
                for ix_d, delta1 in enumerate(omegas_d):
                    psi_lin[ix_E][ix_d] *= dispersion(E, delta1, delta, gamma)
            psi_lin = two_dim_timelens(psi_lin, omegas_E, omegas_d, t, 1 / sigma)
    psi_out = np.reshape(psi_out, size_E * size_delta)
    psi_lin = np.reshape(psi_lin, size_E * size_delta)
    wave_int = [np.conjugate(psi_out[x]) * psi_lin[x] for x in range(len(psi_out))]
    new_wave = np.reshape(wave_int, (size_E, size_delta))
    output = double_Integral(E_min, E_max, delta_min, delta_max, size_E, size_delta, new_wave)
    phase = np.angle(output)
    overlap = np.abs(output)
    fidelity = choi_fidelity(1, overlap, phase)

    wave_int = [np.conjugate(psi_out[x]) * psi_out[x] for x in range(len(psi_out))]
    new_wave = np.reshape(wave_int, (size_E, size_delta))
    norm = double_Integral(E_min, E_max, delta_min, delta_max, size_E, size_delta, new_wave)
    return np.sqrt(fidelity), norm


if __name__ == "__main__":
    size_E = 301
    size_delta = 301
    E_min = -15
    E_max = 15
    delta_min = -15
    delta_max = 15
    N_scatt = 2
    #########################################################################
    # delta and sigma is in units of the decay rate of the two level system #
    # , and we are manually setting the decay rate (gamma) to 1. ############
    #########################################################################
    delta = 1 # Scan between
    sigma = 1 / 2 # scan between 1 and 1/4
    t = 1.2 # Goes from 0 to pi
    gamma = 1 # Keep this fixed to 1
    success_prob, norm = simulate_a_scattering_even(size_E, size_delta, E_min, E_max, delta_min, delta_max, N_scatt, delta, sigma, t)
    print("Success probability: ", success_prob, " with norm: ", norm)