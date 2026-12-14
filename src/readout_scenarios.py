"""Fixed conditional MLX readout transformations, separate from FEM and models.

Legacy differential jitter is not an acquisition-baseline model. The latter
uses an explicitly declared independent per-reading analogue-equivalent noise
scenario. Neither establishes the actual noise of the current curved device.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Readout:
    quantum_uT: tuple = (1.502, 1.502, 2.420)
    polarization_T: float = 1.
    analog_onset_uT: float = 50000.

    def __post_init__(self):
        q = np.asarray(self.quantum_uT, float)
        if (q.shape != (3,) or not np.isfinite(q).all() or np.any(q <= 0)
                or not np.isfinite(self.polarization_T) or self.polarization_T <= 0
                or not np.isfinite(self.analog_onset_uT) or self.analog_onset_uT <= 0):
            raise ValueError('Invalid fixed readout scenario')


def quantize_absolute(values, readout):
    """Signed16 code, zero-centred/TCMP off, nearest-even tie convention.

    Roundoff ties are a numerical convention, not verified converter behaviour.
    Range is conservatively flagged before rounding, as in the original audit.
    """
    a = np.asarray(values, float)
    if a.shape[-1] != 3 or not np.isfinite(a).all():
        raise ValueError('Invalid absolute field array')
    codes = a/np.asarray(readout.quantum_uT)
    clipped = (codes < -32768) | (codes > 32767)
    return np.clip(np.rint(codes), -32768, 32767)*readout.quantum_uT, clipped


def acquire_absolute_samples(samples_uT, readout):
    """Quantize each independent reading, then average along sample axis0."""
    samples = np.asarray(samples_uT, float)
    if samples.ndim < 3 or len(samples) < 1 or samples.shape[-2:] != (17, 3):
        raise ValueError('Expected N readings of17 local tri-axis sensors')
    values, clipped = quantize_absolute(samples, readout)
    digital = np.any(clipped, axis=(0, -2, -1))
    analog = np.any(np.linalg.norm(samples, axis=-1) >= readout.analog_onset_uT, axis=(0, -1))
    return values.mean(axis=0), ~(digital | analog)


def physical_fields(rest_uT_per_T, differential_uT_per_T, readout):
    rest = np.asarray(rest_uT_per_T, float)
    fields = np.asarray(differential_uT_per_T, float)
    if (rest.shape != (17, 3) or fields.ndim != 2 or fields.shape[1] != 51
            or not np.isfinite(rest).all() or not np.isfinite(fields).all()):
        raise ValueError('Expected original17Hall local axes and complete51 signed channels')
    return readout.polarization_T*rest, readout.polarization_T*(rest+fields.reshape(-1, 17, 3))


def quantized_difference(rest, fields, readout):
    zero, loaded = physical_fields(rest, fields, readout)
    baseline, good0 = acquire_absolute_samples(zero[None], readout)
    values, good = acquire_absolute_samples(loaded[None], readout)
    return ((values-baseline)/readout.polarization_T).reshape(-1, 51), good & good0


def legacy_difference_jitter(fields, axis_sigma_uT, standard_normal, readout):
    """Exactly one additive term on deltaB; no extra sqrt2, ADC or baseline."""
    fields, z = np.asarray(fields, float), np.asarray(standard_normal, float)
    sigma = np.asarray(axis_sigma_uT, float)
    if (fields.ndim != 2 or fields.shape[1] != 51 or z.shape != fields.shape
            or sigma.shape != (3,) or np.any(sigma < 0)
            or not np.isfinite(fields).all() or not np.isfinite(z).all() or not np.isfinite(sigma).all()):
        raise ValueError('Invalid legacy difference-jitter declaration')
    return fields+z*np.tile(sigma, 17)/readout.polarization_T


def conditional_acquisition(rest, fields, axis_analogue_sigma_uT, z_base, z_load, readout, *, exact_baseline=False):
    """One shared baseline per session, independent loaded samples per state.

    exact_baseline is a diagnostic: its baseline is the true absolute field,
    with neither noise nor ADC error. The loaded acquisition remains unchanged.
    """
    zero, loaded = physical_fields(rest, fields, readout)
    sigma = np.asarray(axis_analogue_sigma_uT, float)
    zb, zl = np.asarray(z_base, float), np.asarray(z_load, float)
    if (sigma.shape != (3,) or np.any(sigma < 0) or not np.isfinite(sigma).all()
            or zb.ndim != 3 or zb.shape[1:] != (17, 3) or len(zb) < 1
            or zl.shape != (len(zb), len(loaded), 17, 3)
            or not np.isfinite(zb).all() or not np.isfinite(zl).all()):
        raise ValueError('Invalid per-reading conditional noise arrays')
    values, good = acquire_absolute_samples(loaded[None]+zl*sigma, readout)
    if exact_baseline:
        baseline, good0 = zero, bool(np.all(np.linalg.norm(zero, axis=-1) < readout.analog_onset_uT))
        _, clip = quantize_absolute(zero, readout)
        good0 &= not bool(np.any(clip))
    else:
        baseline, good0 = acquire_absolute_samples(zero[None]+zb*sigma, readout)
    return ((values-baseline)/readout.polarization_T).reshape(-1, 51), good & good0


def analogue_equivalent_sigma(total_reading_sigma_uT, legacy_quantum_uT):
    """Conditional variance separation, assuming independent uniform old ADC.

    This declared scenario is not a new-gain noise calibration. Flag rather than
    silently truncate an inconsistent variance budget.
    """
    sigma, quantum = np.asarray(total_reading_sigma_uT, float), np.asarray(legacy_quantum_uT, float)
    if (sigma.shape != (3,) or quantum.shape != (3,) or not np.isfinite([sigma, quantum]).all()
            or np.any(quantum <= 0) or np.any(sigma <= 0) or np.any(sigma**2 <= quantum**2/12)):
        raise ValueError('Old noise and quantization cannot support this conditional variance split')
    return np.sqrt(sigma**2-quantum**2/12)


def range_summary(rest, fields, readout):
    zero, loaded = physical_fields(rest, fields, readout)
    states = np.concatenate((zero[None], loaded))
    _, clipped = quantize_absolute(states, readout)
    norms = np.linalg.norm(states, axis=-1)
    return {'states_including_unloaded': len(states), 'digital_exceeding_states': int(np.any(clipped, axis=(1, 2)).sum()),
            'analog_onset_exceeding_states': int(np.any(norms >= readout.analog_onset_uT, axis=1).sum()),
            'axis_maximum_absolute_uT': np.max(abs(states), axis=(0, 1)).tolist(),
            'maximum_sensor_vector_uT': float(norms.max()),
            'minimum_signed_count_headroom': float(np.minimum(32767-states/readout.quantum_uT, states/readout.quantum_uT+32768).min()),
            'analog_onset_uT': readout.analog_onset_uT,
            'polarization_T': readout.polarization_T}
