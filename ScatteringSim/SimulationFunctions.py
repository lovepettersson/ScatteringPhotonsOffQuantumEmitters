import numpy as np
import scipy
from scipy.integrate import trapezoid as trapz

def choi_fidelity(overlap_1, overlap_2, phase):
    overlap = (1 / 4) * (1 + 2 * overlap_1 - np.exp(-1j*phase) * overlap_2)
    fidelity = np.conjugate(overlap) * overlap
    return fidelity

def lin_val(E, delta1, delta, gamma):
    return ((E / 2 - delta + delta1 - 1j * gamma / 2) * (E / 2 - delta - delta1 - 1j * gamma / 2)) / \
    ((E / 2 - delta + delta1 + 1j * gamma / 2) * (E / 2 - delta - delta1 + 1j * gamma / 2))

def dispersion(E, delta1, delta, gamma):
    E_val = -4j * E * gamma / ((2 * delta - 1j * gamma) * (2 * delta + 1j * gamma))
    E_val_second = -8j * E * E * delta * gamma / ((2 * delta - 1j * gamma) * (2 * delta + 1j * gamma) * \
                                                 (2 * delta - 1j * gamma) * (2 * delta + 1j * gamma))
    delta_val = -32j * delta1 * delta1 * delta * gamma / ((2 * delta - 1j * gamma) * (2 * delta + 1j * gamma) * \
                                                 (2 * delta - 1j * gamma) * (2 * delta + 1j * gamma))
    return np.exp(E_val + E_val_second + delta_val)


def double_Integral(xmin, xmax, ymin, ymax, nx, ny, A):

    dS = ((xmax-xmin)/(nx-1)) * ((ymax-ymin)/(ny-1))

    A_Internal = A[1:-1, 1:-1]

    # sides: up, down, left, right
    (A_u, A_d, A_l, A_r) = (A[0, 1:-1], A[-1, 1:-1], A[1:-1, 0], A[1:-1, -1])

    # corners
    (A_ul, A_ur, A_dl, A_dr) = (A[0, 0], A[0, -1], A[-1, 0], A[-1, -1])

    return dS * (np.sum(A_Internal)\
                + 0.5 * (np.sum(A_u) + np.sum(A_d) + np.sum(A_l) + np.sum(A_r))\
                + 0.25 * (A_ul + A_ur + A_dl + A_dr))

def two_dim_gaussian(omegas_E, omegas, sigma):
    wavefunction = np.zeros(len(omegas_E) * len(omegas))
    wavefunction_out = np.zeros((len(omegas_E), len(omegas)), dtype=complex)
    cnt = 0
    k_value_dict = {}
    for ix, omega1 in enumerate(omegas_E):
        for ix2, omega2 in enumerate(omegas):
            wavefuncval = (np.exp(-((omega1**2)/(4 * sigma * sigma)))) * (np.exp(-((omega2**2)/(sigma * sigma))) / (np.sqrt(np.pi) * sigma))
            wavefunction[cnt] = wavefuncval
            wavefunction_out[ix][ix2] = wavefuncval
            k_value_dict[cnt] = [ix, ix2]
            cnt += 1
    k_value_dict_flipped = {}
    for key in k_value_dict.keys():
        E, delta = k_value_dict[key]
        k_value_dict_flipped[str(E) + "," + str(delta)] = key
    return wavefunction, k_value_dict_flipped, wavefunction_out

def integral(omegas, psi_out, psi_in):
    val_out = 0
    dx = omegas[0] - omegas[1]
    for ix, k in enumerate(psi_out):
        amplitude = k * np.conjugate(psi_in[ix]) * dx
        val_out += amplitude
    return val_out


def non_lin_states(omegas_E, omegas_d, gamma, delta):
    bra = np.zeros((len(omegas_E), len(omegas_d)), dtype=complex)
    ket = np.zeros((len(omegas_E), len(omegas_d)), dtype=complex)
    for ix_E in range(len(omegas_E)):
        for ix_d in range(len(omegas_d)):
            A = 1
            C = 8j * gamma * gamma * (omegas_E[ix_E] - 2 * delta + 1j * gamma) / np.pi
            ket[ix_E][ix_d] = A * C * (1 / (4 * omegas_d[ix_d] * omegas_d[ix_d] - (omegas_E[ix_E] - 2 * delta + 1j * gamma) ** 2))
            bra[ix_E][ix_d] = A * (
                        1 / (4 * omegas_d[ix_d] * omegas_d[ix_d] - (omegas_E[ix_E] - 2 * delta + 1j * gamma) ** 2))
    return bra, ket


def lin_transform(omegas_E, omegas, delta, gamma, wav_in):
    waveout = np.zeros((len(omegas_E), len(omegas)), dtype=complex)
    for ix_E, E in enumerate(omegas_E):
        for ix_d, delta1 in enumerate(omegas):
            t = lin_val(E, delta1, delta, gamma)
            waveout[ix_E][ix_d] = t * wav_in[ix_E][ix_d]
    return waveout

def non_lin_transform(bra, ket, psi_in, omegas_E, omegas_d, gamma, delta):
    for ix_E in range(len(omegas_E)):
        row_out = bra[ix_E]
        row_in = psi_in[ix_E]
        integrate_wave = np.multiply(row_out, row_in)
        new_q_val = trapz(integrate_wave, omegas_d)
        ket[ix_E] *= new_q_val
    lin_part = lin_transform(omegas_E, omegas_d, delta, gamma, psi_in)
    psi_out = np.add(ket, lin_part)
    return psi_out


def lin_transformation(psi_in, omegas_E, omegas_d, gamma, delta):
    psi_transform = lin_transform(omegas_E, omegas_d, delta, gamma, psi_in)
    return psi_transform


def apply_EOM_two_dim(state, omegas1, omegas2, t, sigma=1 / 0.45):
    new_state = np.zeros((len(omegas1), len(omegas2)), dtype=complex)
    for ix, omega1 in enumerate(omegas1):
        for ix2, omega2 in enumerate(omegas2):
            new_state[ix][ix2] = state[ix][ix2] * np.exp(-1j * (np.sin(t) / 2) * (1 / (sigma * sigma))* (omega1 * omega1 * 2 + omega2 * omega2 / 2))
    return new_state

def apply_disp_two_dim(state, omegas1, omegas2, t, sigma = 1 / 0.45):
    new_state = np.zeros((len(omegas1), len(omegas2)), dtype=complex)
    for ix, omega1 in enumerate(omegas1):
        for ix2, omega2 in enumerate(omegas2):
            new_state[ix][ix2] = state[ix][ix2] * np.exp(-1j * (np.tan(t / 2) / 2) * sigma * sigma * (omega1 * omega1 / 2 + omega2 * omega2 * 2))
    return new_state

def two_dim_timelens(state, omegas1, omegas2, t, sigma=1):
    N1 = len(omegas1)
    N2 = len(omegas2)
    size_increase = 2
    state = apply_disp_two_dim(state, omegas1, omegas2, t, sigma)
    yfft = np.fft.fftshift(np.fft.ifft2(state, s=(size_increase * N1, size_increase * N2)))
    position_1 = np.fft.fftshift(2 * np.pi * np.fft.fftfreq(size_increase * N1, omegas1[1] - omegas1[0]))
    position_2 = np.fft.fftshift(2 * np.pi * np.fft.fftfreq(size_increase * N1, omegas1[1] - omegas1[0]))
    yfft = apply_EOM_two_dim(yfft, position_1, position_2, t, sigma)
    yfft = np.fft.ifftshift(yfft)
    iyfft = np.fft.fft2(yfft)
    iyfft = apply_disp_two_dim(iyfft, omegas1, omegas2, t,sigma)
    return iyfft