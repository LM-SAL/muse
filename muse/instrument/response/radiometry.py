"""
Radiometric unit conversions.
"""

from fractions import Fraction

import numpy as np
import xarray as xr

import astropy.constants as const
import astropy.units as u

from muse.instrument.response.detector import _channel_as_angstrom
from muse.utils.documentation import format_docstring
from muse.utils.utils import add_history, coord_as_unit, require_unit
from muse.variables import DEFAULTS_MUSE
from muse.variables_schema import InstrumentDefaults, _required

__all__ = ["transform_flux_units", "transform_response_units"]


def _unit_power(unit: u.UnitBase | str, base: u.UnitBase) -> float | Fraction:
    """
    The exponent of ``base`` in ``unit``, zero when absent.

    A `fractions.Fraction` exponent passes through so the unit arithmetic stays exact.
    """
    unit = u.Unit(unit)
    return unit.powers[unit.bases.index(base)] if base in unit.bases else 0


def _chain_steps(old_unit: u.UnitBase, new_unit: u.UnitBase) -> tuple[float, float, float]:
    """
    How often the photon, electron and DN steps of the detector chain are taken from
    ``old_unit`` to ``new_unit``; zero for a step that is not taken.
    """
    # A step carries the ones downstream of it: DN from photons needs the electron step too.
    dn_steps = _unit_power(new_unit, u.DN) - _unit_power(old_unit, u.DN)
    electron_steps = _unit_power(new_unit, u.electron) - _unit_power(old_unit, u.electron) + dn_steps
    photon_steps = _unit_power(new_unit, u.ph) - _unit_power(old_unit, u.ph) + electron_steps
    return photon_steps, electron_steps, dn_steps


def _detector_chain_factor(
    old_unit: u.UnitBase,
    new_unit: u.UnitBase,
    photon_energy: u.Quantity,
    pair_energy: u.Quantity | None,
    gain: u.Quantity | None,
) -> u.Quantity:
    """
    The factor that converts ``old_unit`` to ``new_unit`` along the detector chain
    energy -> photon -> electron -> data number (DN).

    ``pair_energy`` and ``gain`` are read only when their step is taken.
    """
    photon_steps, electron_steps, dn_steps = _chain_steps(old_unit, new_unit)
    factor = (1 / photon_energy) ** photon_steps
    for name, value, steps in (("pair_energy", pair_energy, electron_steps), ("gain", gain, dn_steps)):
        # A zero would give an infinite flux and a negative value a negative one, without an error.
        if steps and not np.all(np.isfinite(value.value) & (value.value > 0)):
            msg = f"{name} must be finite and positive, got {value}"
            raise ValueError(msg)
    if electron_steps:
        factor = factor * ((photon_energy * u.ph / pair_energy).to(u.electron) / u.ph) ** electron_steps
    if dn_steps:
        factor = factor * (1 / gain) ** dn_steps
    return factor


def _calibration(
    dataset: xr.Dataset, name: str, value: u.Quantity | None, unit: u.UnitBase, like: xr.DataArray, label: str
) -> xr.DataArray | None:
    """
    ``name``, ``"gain"`` or ``"pair_energy"``, in ``unit`` and without coordinates: the
    argument ``value``, one number or an array on the dimensions of ``like``, else the
    coordinate of ``dataset``, else `None`.
    """
    if value is not None:
        return xr.DataArray(value.to_value(unit), dims=like.dims if np.ndim(value) else ())
    if name in dataset.coords:
        return coord_as_unit(dataset, name, unit, f"{label}.{name}")
    return None


def _stated(
    dataset: xr.Dataset,
    converted: xr.DataArray,
    given: dict[str, u.Quantity | None],
    used: dict[str, xr.DataArray | None],
) -> dict:
    """
    The ``gain`` and ``pair_energy`` coordinates of ``dataset`` that a conversion of
    ``converted`` was ``given`` another value for, holding the value it ``used``: the
    next conversion reads them.
    """
    stated = {}
    for name, unit in (("gain", u.electron / u.DN), ("pair_energy", u.eV / u.electron)):
        if given[name] is not None and used[name] is not None and name in dataset.coords:
            # Along the coordinate it replaces, unless that lies along a dimension ``converted`` lacks, where no
            # conversion can read it.
            readable = set(dataset[name].dims) <= set(converted.dims)
            along = used[name].broadcast_like(dataset[name]) if readable else used[name]
            stated[name] = xr.Variable(along.dims, along.values.copy(), {"units": str(unit)})
    return stated


def _chain_conversion(
    old_unit: u.UnitBase,
    new_unit: u.UnitBase,
    variable: xr.DataArray,
    label: str,
    wavelength: xr.DataArray,
    pair_energy: xr.DataArray | None,
    gain: xr.DataArray | None,
) -> tuple[u.Quantity, tuple[str, ...]]:
    """
    The factor of `_detector_chain_factor` for ``variable`` and the dimensions it is on.

    The wavelength (Angstrom), the pair energy (eV / electron) and the gain (electron /
    DN) are paired by dimension name, and each must lie along dimensions of
    ``variable``.
    """
    given = {"pair_energy": pair_energy, "gain": gain}
    wavelength, *rest = xr.broadcast(wavelength, *(array for array in given.values() if array is not None))
    if beside := sorted(set(wavelength.dims) - set(variable.dims)):
        msg = f"the wavelength, gain or pair_energy lies along {beside}, which {label} does not have"
        raise ValueError(msg)
    on = dict(zip((name for name, array in given.items() if array is not None), rest, strict=True))
    photon_energy = (const.h * const.c / (wavelength.values * u.AA)).to(u.erg) / u.ph
    factor = _detector_chain_factor(
        old_unit,
        new_unit,
        photon_energy,
        on["pair_energy"].values * u.eV / u.electron if "pair_energy" in on else None,
        on["gain"].values * u.electron / u.DN if "gain" in on else None,
    )
    return factor, wavelength.dims


@format_docstring(
    "DEFAULTS_MUSE",
    pixel_width_sg="pixel_width_SG",
    pixel_height_sg="pixel_height_SG",
    pixel_width_ci="pixel_width_CI",
    pixel_height_ci="pixel_height_CI",
)
@u.quantity_input(
    channel=u.AA,
    pixel_width=u.arcsec,
    pixel_height=u.arcsec,
    gain=u.electron / u.DN,
    pair_energy=u.eV / u.electron,
)
def transform_response_units(
    response: xr.Dataset,
    new_units: str,
    *,
    channel: u.Quantity | None = None,
    detector: str = "SG",
    pixel_width: u.Quantity | None = None,
    pixel_height: u.Quantity | None = None,
    gain: u.Quantity | None = None,
    pair_energy: u.Quantity | None = None,
    instrument_defaults: InstrumentDefaults | None = None,
) -> xr.Dataset:
    """
    Convert the radiometric units of a response, in wavelength space or on the detector.

    Steps along the detector chain energy -> photon -> electron -> data number (DN), and
    from per steradian to per detector pixel, as ``new_units`` requires.

    Convert before `muse.instrument.map_response_to_ci_detector`, or after it where it
    keeps the bins apart, and before or after
    `muse.instrument.map_response_to_sg_detector`; both pass the units through.

    Parameters
    ----------
    response : `xarray.Dataset`
        With ``spectral_response`` and ``wavelength_grid``, e.g. from
        `muse.instrument.create_spectral_response`, or with ``detector_response`` and
        ``detector_wavelength``, e.g. from `muse.instrument.read_response`.
    new_units : `str`
        Target units, as an `astropy.units.Unit` string, e.g.,
        ``"1e-27 cm5 ph / (Angstrom s)"``.
    channel : `astropy.units.Quantity`, optional
        Nominal MUSE channel wavelength, which selects the default ``gain`` and
        ``pair_energy``; required unless both are given or are coordinates of ``response``.
    detector : {{"SG", "CI"}}, optional
        Detector whose default calibration to use, case-insensitive, by default ``"SG"``.
    pixel_width, pixel_height : `astropy.units.Quantity`, optional
        Pixel angular size, read only for a conversion from or to per steradian. If
        `None`, {pixel_width_sg} by {pixel_height_sg} for SG or
        {pixel_width_ci} by {pixel_height_ci} for CI.
    gain, pair_energy : `astropy.units.Quantity`, optional
        Camera gain, convertible to electron/DN, and mean energy that frees one
        electron-hole pair in silicon. If `None`, the coordinate of that name of
        ``response``, else the channel's value from ``instrument_defaults``. A value
        given here and read replaces that coordinate in the result.
    instrument_defaults : `~muse.variables_schema.InstrumentDefaults`, optional
        The pixel sizes and calibrations to fall back on, by default
        `~muse.variables.DEFAULTS_MUSE`.

    Returns
    -------
    `xarray.Dataset`
        Copy of ``response`` whose ``spectral_response`` or ``detector_response`` is
        scaled to ``new_units``.
    """
    if not isinstance(detector, str) or detector.lower() not in ("sg", "ci"):
        msg = "detector must be 'SG' or 'CI' (case-insensitive)"
        raise ValueError(msg)
    detector = detector.lower()
    on_detector = "detector_response" in response and "spectral_response" not in response
    variable, grid = (
        ("detector_response", "detector_wavelength") if on_detector else ("spectral_response", "wavelength_grid")
    )
    old_unit = require_unit(response, variable, f"response.{variable}")
    new_unit = u.Unit(new_units)
    photon_steps, electron_steps, dn_steps = _chain_steps(old_unit, new_unit)
    spectral = {"detector_x_pixel", "wavelength_bin"} & set(response[variable].dims)
    if on_detector and not spectral and (photon_steps or electron_steps):
        msg = (
            "response.detector_response has no detector_x_pixel or wavelength_bin dimension, so it is an imager's, "
            "integrated over its band: convert it before muse.instrument.map_response_to_ci_detector"
        )
        raise ValueError(msg)
    wavelength = coord_as_unit(response, grid, u.AA, f"response.{grid}")

    defaults = DEFAULTS_MUSE if instrument_defaults is None else instrument_defaults
    suffix = detector.upper()

    gain_on = _calibration(response, "gain", gain, u.electron / u.DN, wavelength, "response")
    pair_energy_on = _calibration(response, "pair_energy", pair_energy, u.eV / u.electron, wavelength, "response")
    stated = _stated(
        response,
        response[variable],
        {"gain": gain, "pair_energy": pair_energy},
        {"gain": gain_on if dn_steps else None, "pair_energy": pair_energy_on if electron_steps else None},
    )
    if gain_on is None or pair_energy_on is None:
        if channel is None:
            msg = "channel is required unless both gain and pair_energy are given"
            raise ValueError(msg)
        # Only the tables a value comes from: the CI ones may hold different channels.
        gains = _required(defaults, f"gain_{suffix}") if gain_on is None else None
        pair_energies = _required(defaults, f"pair_energy_{suffix}") if pair_energy_on is None else None
        channel_value = _channel_as_angstrom(channel, (pair_energies if gains is None else gains)["channel"], detector)
        try:
            if gain_on is None:
                gain_on = xr.DataArray(gains.sel(channel=channel_value).data.to_value(u.electron / u.DN))
            if pair_energy_on is None:
                pair_energy_on = xr.DataArray(pair_energies.sel(channel=channel_value).data.to_value(u.eV / u.electron))
        except KeyError:
            msg = f"unsupported MUSE {detector.upper()} channel {channel}"
            raise ValueError(msg) from None
    # For add_history, whose record read_response turns into a product's coordinates.
    gain = gain_on.values * u.electron / u.DN if gain is None else gain
    pair_energy = pair_energy_on.values * u.eV / u.electron if pair_energy is None else pair_energy

    factor, dims = _chain_conversion(
        old_unit, new_unit, response[variable], f"response.{variable}", wavelength, pair_energy_on, gain_on
    )
    if pixel_steps := _unit_power(new_unit, u.sr) - _unit_power(old_unit, u.sr):
        # Read only for this step: add_history records them, and the response may state another imager's pixel.
        pixel_width = _required(defaults, f"pixel_width_{suffix}") if pixel_width is None else pixel_width
        pixel_height = _required(defaults, f"pixel_height_{suffix}") if pixel_height is None else pixel_height
        factor = (pixel_width * pixel_height).to(u.sr) ** pixel_steps * factor
    try:
        residual = (1.0 * old_unit * factor.unit).to_value(new_unit)
    except u.UnitConversionError as exc:
        msg = f"response.{variable} units {old_unit} are not convertible to {new_unit}"
        raise ValueError(msg) from exc

    converted = (response[variable] * xr.DataArray(factor.value * residual, dims=dims)).assign_attrs(
        {**response[variable].attrs, "units": str(new_unit)}
    )
    result = response.assign({variable: converted}).assign_coords(stated)
    add_history(result, locals(), transform_response_units)
    return result


@u.quantity_input(gain=u.electron / u.DN, pair_energy=u.eV / u.electron)
def transform_flux_units(
    spectrum: xr.Dataset,
    new_units: str,
    *,
    wavelength: str = "line_wavelength",
    detector: str = "SG",
    gain: u.Quantity | None = None,
    pair_energy: u.Quantity | None = None,
    instrument_defaults: InstrumentDefaults | None = None,
) -> xr.Dataset:
    """
    Convert the flux of a spectrum between photons, electrons and data numbers (DN).

    A photon frees ``h c / wavelength / pair_energy`` electrons and ``gain`` electrons make
    one DN. The rest of the unit, such as ``/ s``, can only change to an equivalent one,
    such as ``/ min``.

    Parameters
    ----------
    spectrum : `xarray.Dataset`
        E.g. from `muse.synthesis.vdem_synthesis`, with units on ``flux`` and on a
        ``line_wavelength`` coordinate along one dimension of ``flux``, such as ``line``
        or ``channel``. With a NaN line wavelength, as for the continuum or a channel
        summed over lines of different wavelengths, the spectrum cannot be converted
        between photons and electrons or DN at the default ``wavelength``.
    new_units : `str`
        Target units, as an `astropy.units.Unit` string, e.g. ``"DN / s"``.
    wavelength : `str`, optional
        The coordinate of ``spectrum`` that gives the photons their wavelength, along
        dimensions of ``flux``, by default ``"line_wavelength"``. ``"detector_wavelength"``,
        which a spectrum keeps while its slits are not summed, also converts a channel
        summed over lines of different wavelengths.
    detector : {"SG", "CI"}, optional
        Detector whose default calibration to use, case-insensitive, by default
        ``"SG"``.
    gain, pair_energy : `astropy.units.Quantity`, optional
        Camera gain, convertible to electron/DN, and mean energy that frees one
        electron-hole pair in silicon, each one value or one for each value of the
        ``wavelength`` coordinate. If `None`, the coordinate of that name of ``spectrum``,
        else each line's channel value from ``instrument_defaults``. ``gain`` is read only
        for a conversion to or from DN, ``pair_energy`` only for one between photons and
        electrons or DN. A value given here and read replaces that coordinate in the
        result.
    instrument_defaults : `~muse.variables_schema.InstrumentDefaults`, optional
        The calibrations to fall back on, by default `~muse.variables.DEFAULTS_MUSE`.

    Returns
    -------
    `xarray.Dataset`
        Copy of ``spectrum`` whose ``flux`` is in ``new_units``.

    Raises
    ------
    ValueError
        If ``flux`` or the ``wavelength`` coordinate has no units, the detector chain cannot take
        ``flux`` to ``new_units``, or a default is needed and ``spectrum`` has no
        ``channel`` coordinate or a channel ``detector`` lacks.
    """
    if not isinstance(detector, str) or detector.lower() not in ("sg", "ci"):
        msg = "detector must be 'SG' or 'CI' (case-insensitive)"
        raise ValueError(msg)
    old_unit = require_unit(spectrum, "flux", "spectrum.flux")
    new_unit = u.Unit(new_units)
    photon_wavelength = coord_as_unit(spectrum, wavelength, u.AA, f"spectrum.{wavelength}")
    if not photon_wavelength.dims or not set(photon_wavelength.dims) <= set(spectrum.flux.dims):
        msg = f"spectrum.{wavelength} must lie along dimensions of spectrum.flux"
        raise ValueError(msg)

    photon_steps, electron_steps, dn_steps = _chain_steps(old_unit, new_unit)
    if (photon_steps or electron_steps) and not np.isfinite(photon_wavelength.values).all():
        if photon_wavelength.ndim > 1:
            msg = f"cannot convert between photons and electrons or DN: spectrum.{wavelength} is not finite everywhere"
            raise ValueError(msg)
        dim = photon_wavelength.dims[0]
        without = spectrum[dim].values[~np.isfinite(photon_wavelength.values)].tolist()
        msg = (
            f"cannot convert between photons and electrons or DN: {dim} {without} have no line wavelength. "
            "Convert before summing the lines of a channel, select the entries that have one, or convert with "
            "wavelength='detector_wavelength' while the slits are not summed."
        )
        raise ValueError(msg)
    # Read only for the step that needs it: a spectrum in electrons has no use for a pair energy it lacks.
    gain_on = (
        _calibration(spectrum, "gain", gain, u.electron / u.DN, photon_wavelength, "spectrum") if dn_steps else None
    )
    pair_energy_on = (
        _calibration(spectrum, "pair_energy", pair_energy, u.eV / u.electron, photon_wavelength, "spectrum")
        if electron_steps
        else None
    )
    stated = _stated(
        spectrum,
        spectrum.flux,
        {"gain": gain, "pair_energy": pair_energy},
        {"gain": gain_on, "pair_energy": pair_energy_on},
    )
    needs_gain, needs_pair_energy = bool(dn_steps) and gain_on is None, bool(electron_steps) and pair_energy_on is None
    if needs_gain or needs_pair_energy:
        if "channel" not in spectrum.coords:
            msg = "spectrum has no channel coordinate to select the default calibration; pass gain and pair_energy"
            raise ValueError(msg)
        defaults = DEFAULTS_MUSE if instrument_defaults is None else instrument_defaults
        try:
            if needs_gain:
                table = _required(defaults, f"gain_{detector.upper()}").sel(channel=spectrum.channel)
                gain_on = xr.DataArray(table.data.to_value(u.electron / u.DN), dims=table.dims)
            if needs_pair_energy:
                table = _required(defaults, f"pair_energy_{detector.upper()}").sel(channel=spectrum.channel)
                pair_energy_on = xr.DataArray(table.data.to_value(u.eV / u.electron), dims=table.dims)
        except KeyError:
            channels = np.unique(spectrum.channel.values).tolist()
            msg = f"unsupported MUSE {detector.upper()} channel among {channels}"
            raise ValueError(msg) from None

    # Not read below: add_history stores from locals() the calibration that was used.
    if gain is None and gain_on is not None:
        gain = gain_on.values * u.electron / u.DN
    if pair_energy is None and pair_energy_on is not None:
        pair_energy = pair_energy_on.values * u.eV / u.electron
    factor, dims = _chain_conversion(
        old_unit, new_unit, spectrum.flux, "spectrum.flux", photon_wavelength, pair_energy_on, gain_on
    )
    try:
        residual = (1.0 * old_unit * factor.unit).to_value(new_unit)
    except u.UnitConversionError as exc:
        msg = (
            f"spectrum.flux units {old_unit} are not convertible to {new_unit} "
            "along the detector chain photon -> electron -> DN"
        )
        raise ValueError(msg) from exc

    flux = (spectrum.flux * xr.DataArray(factor.value * residual, dims=dims)).assign_attrs(
        {**spectrum.flux.attrs, "units": str(new_unit)}
    )
    result = spectrum.assign(flux=flux).assign_coords(stated)
    add_history(result, locals(), transform_flux_units)
    return result
