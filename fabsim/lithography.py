"""Step 3 - Projection lithography: partially coherent imaging.

Method: Fourier optics with Abbe's source integration. Each point of the
illuminator is a tilted plane wave; the lens passes only spatial frequencies
inside NA/lambda; intensities from all source points add.
Scalar model with a constant-threshold resist. No polarisation or mask-3D effects.
"""
import numpy as np


def source_points(sigma=0.7, n=7, sigma_inner=0.0):
    """Points filling a disc (or annulus) of partial coherence sigma."""
    s = np.linspace(-sigma, sigma, n)
    sx, sy = np.meshgrid(s, s)
    r = np.hypot(sx, sy)
    keep = (r <= sigma + 1e-9) & (r >= sigma_inner - 1e-9)
    return np.column_stack([sx[keep], sy[keep]])


def aerial_image(mask, pixel, wavelength=193.0, na=1.35, source=None,
                 defocus=0.0, n_medium=1.44):
    """Aerial image of a periodic 2D mask transmission; lengths in nm.

    An open frame images to intensity 1.
    """
    source = source_points() if source is None else source
    spectrum = np.fft.fft2(mask)
    fx = np.fft.fftfreq(mask.shape[1], pixel)[None, :]
    fy = np.fft.fftfreq(mask.shape[0], pixel)[:, None]
    cutoff = na / wavelength
    image = np.zeros(mask.shape)
    for sx, sy in source:
        px, py = fx + sx * cutoff, fy + sy * cutoff
        rho2 = px ** 2 + py ** 2
        pupil = (rho2 <= cutoff ** 2 * (1 + 1e-9)).astype(complex)
        if defocus:
            kz = np.sqrt(np.maximum((n_medium / wavelength) ** 2 - rho2, 0.0))
            pupil *= np.exp(2j * np.pi * defocus * (kz - n_medium / wavelength))
        image += np.abs(np.fft.ifft2(spectrum * pupil)) ** 2
    return image / len(source)


def acid_diffusion(image, pixel, length):
    """Post-exposure bake: periodic Gaussian blur with diffusion length [nm]."""
    fx = np.fft.fftfreq(image.shape[1], pixel)[None, :]
    fy = np.fft.fftfreq(image.shape[0], pixel)[:, None]
    kernel = np.exp(-2 * (np.pi * length) ** 2 * (fx ** 2 + fy ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(image) * kernel))


def develop(image, threshold=0.3, dose=1.0):
    """Positive resist: True where resist REMAINS after development."""
    return image * dose < threshold


def contrast(image):
    hi, lo = image.max(), image.min()
    return (hi - lo) / (hi + lo)


def k1_factor(cd, wavelength=193.0, na=1.35):
    """Rayleigh k1 = CD * NA / lambda; 0.25 is the single-exposure limit."""
    return cd * na / wavelength
