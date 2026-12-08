"""
Map wavelength-space responses onto detectors.
"""

import numbers

import numpy as np
import xarray as xr

import astropy.units as u

from muse.utils.utils import _require_increasing_axis, add_history, coord_as_unit, require_unit
from muse.variables import DEFAULTS_MUSE
from muse.variables_schema import InstrumentDefaults, _required

__all__ = ["map_response_to_ci_detector", "map_response_to_sg_detector"]

_ACCEPTED_SG_RESPONSE_UNITS = tuple(unit * u.cm**5 / (u.AA * u.s) for unit in (u.erg / u.sr, u.ph, u.DN))
_ACCEPTED_CI_RESPONSE_UNITS = tuple(
    unit * emission_measure / (u.AA * u.s)
    for unit in (u.erg / u.sr, u.ph, u.DN)
    for emission_measure in (u.cm**3, u.cm**5)
)


def _channel_as_angstrom(channel: u.Quantity, allowed_channels: xr.DataArray | None, detector: str) -> int | float:
    if not channel.isscalar:
        msg = "channel must be a scalar wavelength"
        raise ValueError(msg)
    channel_value = channel.to_value(u.AA)
    if not np.isfinite(channel_value) or channel_value <= 0:
        msg = "channel must be a finite, positive wavelength"
        raise ValueError(msg)
    if allowed_channels is None:
        return channel_value
    allowed = np.asarray(allowed_channels)
    matches = np.isclose(allowed, channel_value, rtol=0, atol=1e-12)
    if not matches.any():
        msg = f"unsupported MUSE {detector.upper()} channel {channel}"
        raise ValueError(msg)
    return allowed[matches][0].item()


def _validate_spectral_response(
    response: xr.Dataset, *, accepted_units: tuple[u.UnitBase, ...] = _ACCEPTED_SG_RESPONSE_UNITS
) -> tuple[u.UnitBase, xr.DataArray, xr.DataArray]:
    required = {"spectral_response", "wavelength_grid", "line_wavelength"}
    missing = sorted(required - set(response.variables))
    if missing:
        msg = f"response is missing required variables: {', '.join(missing)}"
        raise ValueError(msg)
    if "wavelength_bin" not in response.spectral_response.dims:
        msg = "response.spectral_response must include a wavelength_bin dimension"
        raise ValueError(msg)
    if "line" not in response.spectral_response.dims:
        msg = "response.spectral_response must include a line dimension"
        raise ValueError(msg)
    if response.wavelength_grid.dims != ("wavelength_bin",):
        msg = "response.wavelength_grid must be one-dimensional along wavelength_bin"
        raise ValueError(msg)
    if response.line_wavelength.dims != ("line",):
        msg = "response.line_wavelength must be one-dimensional along line"
        raise ValueError(msg)

    normalization = response.attrs.get("normalization")
    if not isinstance(normalization, numbers.Real) or not np.isfinite(normalization) or normalization <= 0:
        msg = "response normalization must be a finite, positive number"
        raise ValueError(msg)
    response_unit = require_unit(response, "spectral_response", "response.spectral_response")
    if not any(response_unit.is_equivalent(accepted) for accepted in accepted_units):
        accepted = ", ".join(str(unit) for unit in accepted_units)
        msg = f"response.spectral_response units must be convertible to one of {accepted}"
        raise ValueError(msg)
    wavelength_grid = coord_as_unit(response, "wavelength_grid", u.AA, "response.wavelength_grid")
    line_wavelength = coord_as_unit(response, "line_wavelength", u.AA, "response.line_wavelength")
    _require_increasing_axis(wavelength_grid, "response.wavelength_grid", positive=True)
    return response_unit, wavelength_grid, line_wavelength


@u.quantity_input(
    channel=u.AA,
    dispersion=u.AA / u.pix,
    pixels_between_slits=u.pix,
    wavelength_start=u.AA,
)
def map_response_to_sg_detector(
    response: xr.Dataset,
    *,
    channel: u.Quantity | None = None,
    number_of_slits: int | None = None,
    dispersion: u.Quantity | None = None,
    pixels_between_slits: u.Quantity | None = None,
    detector_x_pixels: int | None = None,
    wavelength_start: u.Quantity | None = None,
    instrument_defaults: InstrumentDefaults | None = None,
) -> xr.Dataset:
    """
    Map one wavelength-space response onto a multi-slit detector.

    Pass ``channel`` for the MUSE SG geometry, or give the geometry explicitly. Apply the
    effective area first, in `muse.instrument.create_spectral_response`.

    The response is sampled at each pixel center, so lines narrower than about a pixel
    are not resolved accurately.

    .. warning::

        Radiometric units pass through; convert them with
        `muse.instrument.transform_response_units`.

    Parameters
    ----------
    response : `xarray.Dataset`
        With ``spectral_response``, ``wavelength_grid`` and ``line_wavelength``.
    channel : `astropy.units.Quantity`, optional
        Nominal MUSE SG channel wavelength, e.g. 171 Angstrom; fills omitted geometry
        from ``instrument_defaults`` and is recorded on the output. Without it,
        ``number_of_slits``, ``dispersion``, ``detector_x_pixels`` and ``wavelength_start``
        are required.
    number_of_slits : `int`, optional
        Number of simultaneous slits.
    dispersion : `astropy.units.Quantity`, optional
        Wavelength step between adjacent detector pixels. If `None`, the channel's slit
        separation over ``pixels_between_slits``.
    pixels_between_slits : `astropy.units.Quantity`, optional
        Detector pixels between adjacent slits. Required for an explicit
        multi-slit geometry; a single slit still uses it for the default ``dispersion``.
    detector_x_pixels : `int`, optional
        Number of spectral detector pixels.
    wavelength_start : `astropy.units.Quantity`, optional
        Wavelength at detector pixel zero for slit zero.
    instrument_defaults : `~muse.variables_schema.InstrumentDefaults`, optional
        Where a ``channel`` takes its geometry from, by default
        `~muse.variables.DEFAULTS_MUSE`.

    Returns
    -------
    `xarray.Dataset`
        ``detector_response``, ``response.spectral_response`` at each pixel center
        times ``dispersion``, so per Angstrom becomes per pixel, with
        ``detector_wavelength`` and ``line_wavelength`` coordinates in Angstrom.
    """
    instrument_defaults = DEFAULTS_MUSE if instrument_defaults is None else instrument_defaults
    response_unit, wavelength_grid, line_wavelength = _validate_spectral_response(response)
    line_wavelength = np.asarray(line_wavelength)
    channel_value = None
    if channel is not None:
        defaults = instrument_defaults
        channel_value = _channel_as_angstrom(channel, _required(defaults, "channel_spectral_order_SG").channel, "sg")
        number_of_slits = defaults.number_of_slits_SG if number_of_slits is None else number_of_slits
        pixels_between_slits = (
            defaults.pixels_between_slits_SG if pixels_between_slits is None else pixels_between_slits
        )
        detector_x_pixels = (
            _required(defaults, "detector_x_pixels_SG") if detector_x_pixels is None else detector_x_pixels
        )
        wavelength_start = (
            _required(defaults, "wavelength_start_SG").sel(channel=channel_value).data
            if wavelength_start is None
            else wavelength_start
        )
    else:
        missing = [
            name
            for name, value in (
                ("number_of_slits", number_of_slits),
                ("dispersion", dispersion),
                ("detector_x_pixels", detector_x_pixels),
                ("wavelength_start", wavelength_start),
            )
            if value is None
        ]
        if missing:
            msg = f"channel or explicit detector geometry is required; missing: {', '.join(missing)}"
            raise ValueError(msg)

    for name, value in (("number_of_slits", number_of_slits), ("detector_x_pixels", detector_x_pixels)):
        if not isinstance(value, numbers.Integral) or isinstance(value, (bool, np.bool_)) or value <= 0:
            msg = f"{name} must be a positive integer"
            raise ValueError(msg)
    # Also with a channel: instrument_defaults may lack the spacing, and every slit would then fall on one place.
    if number_of_slits > 1 and pixels_between_slits is None:
        msg = f"missing: pixels_between_slits, which {number_of_slits} slits need"
        raise ValueError(msg)

    for name, value in (
        ("pixels_between_slits", pixels_between_slits),
        ("wavelength_start", wavelength_start),
    ):
        if value is None:
            continue
        if not value.isscalar or not np.isfinite(value.value) or value.value <= 0:
            msg = f"{name} must be a finite, positive scalar"
            raise ValueError(msg)
    slit_separation = None
    if dispersion is None:
        separations = _required(instrument_defaults, "spectral_slit_separation_SG")
        slit_separation = separations.sel(channel=channel_value).data
        dispersion = slit_separation / pixels_between_slits
    elif pixels_between_slits is not None:
        slit_separation = pixels_between_slits * dispersion
    if not dispersion.isscalar or not np.isfinite(dispersion.value) or dispersion.value <= 0:
        msg = "dispersion must be a finite, positive scalar"
        raise ValueError(msg)

    dispersion_value = dispersion.to_value(u.AA / u.pix)
    slit_offset = 0 if pixels_between_slits is None else pixels_between_slits.to_value(u.pix) * dispersion_value
    detector_start = wavelength_start.to_value(u.AA)
    detector_wavelength_values = detector_start + np.arange(detector_x_pixels) * dispersion_value
    detector_wavelength = xr.DataArray(
        detector_wavelength_values[:, np.newaxis] - np.arange(number_of_slits)[np.newaxis, :] * slit_offset,
        dims=("detector_x_pixel", "slit"),
        coords={"slit": np.arange(number_of_slits), "detector_x_pixel": np.arange(detector_x_pixels)},
        attrs={"units": str(u.AA)},
    )

    spectral_response = response.spectral_response.assign_coords(wavelength_grid=wavelength_grid).swap_dims(
        wavelength_bin="wavelength_grid"
    )
    kept = {name: coord for name, coord in spectral_response.coords.items() if "wavelength_grid" not in coord.dims}
    spectral_response = spectral_response.drop_vars(
        [name for name in spectral_response.coords if name not in kept and name != "wavelength_grid"]
    )
    leading_dims = [dim for dim in spectral_response.dims if dim != "wavelength_grid"]
    if isinstance(spectral_response.data, np.ndarray):
        # One slit at a time, so the interpolation temporaries are one slit's, not the whole result's.
        values = np.empty((*(spectral_response.sizes[dim] for dim in leading_dims), number_of_slits, detector_x_pixels))
        for slit in range(number_of_slits):
            on_slit = spectral_response.interp(
                wavelength_grid=detector_wavelength.isel(slit=slit, drop=True), kwargs={"fill_value": 0}
            )
            values[..., slit, :] = on_slit.transpose(*leading_dims, "detector_x_pixel").values
        values *= dispersion_value
        mapped = xr.DataArray(
            values,
            dims=(*leading_dims, "slit", "detector_x_pixel"),
            coords={
                **kept,
                "slit": detector_wavelength.slit,
                "detector_x_pixel": detector_wavelength.detector_x_pixel,
                "detector_wavelength": detector_wavelength,
            },
        )
    else:
        # A chunked response stays lazy: dask evaluates the one interpolation chunk by chunk.
        mapped = spectral_response.interp(wavelength_grid=detector_wavelength, kwargs={"fill_value": 0})
        mapped = (mapped.drop_vars("wavelength_grid") * dispersion_value).transpose(
            *leading_dims, "slit", "detector_x_pixel"
        )
        mapped = mapped.assign_coords(detector_wavelength=detector_wavelength)
    mapped.attrs = {**response.spectral_response.attrs, "units": str(response_unit * u.AA)}
    mapped.detector_wavelength.attrs["units"] = str(u.AA)

    result = response.drop_dims("wavelength_bin")
    result = result.assign(detector_response=mapped).assign_coords(
        line_wavelength=("line", line_wavelength, {"units": str(u.AA)}),
    )
    if channel_value is not None:
        result = result.assign_coords(
            channel=("line", np.full(response.sizes["line"], channel_value), {"units": str(u.AA)})
        )
    if slit_separation is not None:
        # No product name states it; mAngstrom to 12 digits, as Angstrom gives 410.00000000000006.
        result = result.assign_attrs(spectral_slit_separation=f"{slit_separation.to_value(u.mAA):.12g} mAngstrom")
    add_history(result, locals(), map_response_to_sg_detector)
    return result


@u.quantity_input(channel=u.AA)
def map_response_to_ci_detector(response: xr.Dataset, *, channel: u.Quantity, sum_bins: bool = True) -> xr.Dataset:
    """
    Integrate one wavelength-space response over an imaging band.

    Parameters
    ----------
    response : `xarray.Dataset`
        With ``spectral_response``, ``wavelength_grid`` and ``line_wavelength``, on a
        grid that may be non-uniform. With ``wavelength_bounds``, each bin times its
        width is summed, exact for the ``bin_method="average"`` of
        `muse.instrument.create_spectral_response`; without, the trapezoidal rule is
        used.
    channel : `astropy.units.Quantity`
        Nominal channel wavelength recorded in the output coordinates.
    sum_bins : `bool`, optional
        By default `True`. `False` keeps the bins apart, each times its width: the
        response of the imager at each wavelength it collects, as that of a spectrograph
        is at each pixel of its detector, for what depends on the wavelength of a photon.
        It needs ``wavelength_bounds``.

    Returns
    -------
    `xarray.Dataset`
        ``detector_response``, ``response.spectral_response`` integrated over
        wavelength, with ``channel`` and ``detector_wavelength`` coordinates along
        ``line``. With ``sum_bins=False``, ``detector_response`` keeps
        ``wavelength_bin`` and ``detector_wavelength`` is the center of each bin.
    """
    response_unit, wavelength_grid, line_wavelength = _validate_spectral_response(
        response, accepted_units=_ACCEPTED_CI_RESPONSE_UNITS
    )
    line_wavelength = np.asarray(line_wavelength)
    channel_value = _channel_as_angstrom(channel, None, "ci")

    spectral_response = response.spectral_response.assign_coords(wavelength_grid=wavelength_grid)
    if "wavelength_bounds" in response.coords:
        bounds = response.wavelength_bounds
        if "units" not in bounds.attrs:
            # A netCDF file keeps the units of the bounds on the grid alone, as the CF conventions prescribe.
            bounds = bounds.assign_attrs(units=response.wavelength_grid.attrs.get("units"))
        bounds = coord_as_unit(
            response.assign_coords(wavelength_bounds=bounds), "wavelength_bounds", u.AA, "response.wavelength_bounds"
        )
        width = bounds.isel(bound=1) - bounds.isel(bound=0)
        mapped = spectral_response * width
        if sum_bins:
            mapped = mapped.sum("wavelength_bin")
    elif not sum_bins:
        msg = "sum_bins=False needs response.wavelength_bounds, which give each bin its width"
        raise ValueError(msg)
    else:
        if wavelength_grid.size < 2:
            msg = "response.wavelength_grid must contain at least two points for integration without wavelength_bounds"
            raise ValueError(msg)
        mapped = spectral_response.integrate("wavelength_grid")
    mapped.attrs = {**response.spectral_response.attrs, "units": str(response_unit * u.AA)}

    if sum_bins:
        detector_wavelength = ("line", np.full(response.sizes["line"], channel_value, dtype=float))
    else:
        mapped = mapped.drop_vars("wavelength_grid")
        detector_wavelength = ("wavelength_bin", np.asarray(wavelength_grid))
    result = response.drop_dims("wavelength_bin")
    result = result.assign(detector_response=mapped).assign_coords(
        line_wavelength=("line", line_wavelength, {"units": str(u.AA)}),
        channel=("line", np.full(response.sizes["line"], channel_value), {"units": str(u.AA)}),
        detector_wavelength=(*detector_wavelength, {"units": str(u.AA)}),
    )
    add_history(result, locals(), map_response_to_ci_detector)
    return result
