import attrs
import numpy as np
import pytest
import xarray as xr

import astropy.constants as const
import astropy.units as u

from muse.instrument.response.detector import map_response_to_sg_detector
from muse.instrument.response.radiometry import transform_flux_units, transform_response_units
from muse.variables import DEFAULTS_MUSE


def _spectral_response() -> xr.Dataset:
    wavelength = np.array([170.0, 171.0, 172.0])
    return xr.Dataset(
        {
            "spectral_response": (
                ("line", "wavelength_bin"),
                np.ones((1, wavelength.size)),
                {"units": "1e-27 erg cm5 / (Angstrom s sr)"},
            )
        },
        coords={
            "line": ["Fe IX 171.073"],
            "wavelength_grid": ("wavelength_bin", wavelength, {"units": "Angstrom"}),
        },
        attrs={"normalization": 1e-27},
    )


def test_transform_response_units_energy_to_photons():
    response = _spectral_response()
    original = response.copy(deep=True)
    pixel_width = 0.4 * u.arcsec
    pixel_height = 0.167 * u.arcsec

    converted = transform_response_units(
        response,
        "1e-27 cm5 ph / (Angstrom s)",
        channel=171 * u.AA,
        pixel_width=pixel_width,
        pixel_height=pixel_height,
    )

    wavelength = response.wavelength_grid.values * u.AA
    solid_angle = (pixel_width * pixel_height).to_value(u.sr)
    photon_energy = (const.h * const.c / wavelength).to_value(u.erg)
    np.testing.assert_allclose(converted.spectral_response.isel(line=0), solid_angle / photon_energy)
    assert u.Unit(converted.spectral_response.attrs["units"]) == u.Unit("1e-27 cm5 ph / (Angstrom s)")
    assert converted.attrs["history"][-1].startswith("transform_response_units(")
    xr.testing.assert_identical(response, original)


def test_transform_response_units_photons_to_data_numbers():
    response = _spectral_response()
    gain = 8 * u.electron / u.DN
    photons = transform_response_units(response, "1e-27 cm5 ph / (Angstrom s)", channel=171 * u.AA)

    data_numbers = transform_response_units(photons, "1e-27 cm5 DN / (Angstrom s)", channel=171 * u.AA, gain=gain)

    # The photon energy, hc = 12398 eV Angstrom over the wavelength, over the pair energy and the gain.
    wavelength = response.wavelength_grid.values
    pair_energy = DEFAULTS_MUSE.pair_energy_SG.sel(channel=171).item().to_value(u.eV / u.electron)
    expected = photons.spectral_response * (12398.0 / wavelength / pair_energy / gain.to_value(u.electron / u.DN))
    np.testing.assert_allclose(data_numbers.spectral_response, expected, rtol=1e-4)
    assert u.Unit(data_numbers.spectral_response.attrs["units"]) == u.Unit("1e-27 cm5 DN / (Angstrom s)")


def test_transform_response_units_needs_a_channel_for_a_default_calibration():
    with pytest.raises(ValueError, match="channel is required"):
        transform_response_units(_spectral_response(), "1e-27 cm5 DN / (Angstrom s)", gain=2.5 * u.electron / u.DN)


def test_transform_response_units_takes_the_calibration_of_its_channel():
    channels = {"coords": {"channel": [108, 171, 284]}, "dims": "channel"}
    defaults = attrs.evolve(
        DEFAULTS_MUSE,
        gain_SG=xr.DataArray([8.0, 10.0, 12.0] * u.electron / u.DN, **channels),
        pair_energy_SG=xr.DataArray([3.0, 3.65, 4.0] * u.eV / u.electron, **channels),
    )
    target = "1e-27 cm5 DN / (Angstrom s)"

    # the channel in nm picks the 284 values from the tables
    default = transform_response_units(_spectral_response(), target, channel=28.4 * u.nm, instrument_defaults=defaults)
    explicit = transform_response_units(
        _spectral_response(), target, gain=12 * u.electron / u.DN, pair_energy=4.0 * u.eV / u.electron
    )

    np.testing.assert_allclose(default.spectral_response, explicit.spectral_response)


def test_transform_response_units_round_trips():
    # Converting back takes each step of the chain with the opposite sign.
    response = _spectral_response()
    original_units = response.spectral_response.attrs["units"]

    forward = transform_response_units(response, "1e-27 cm5 DN / (Angstrom s)", channel=171 * u.AA)
    back = transform_response_units(forward, original_units, channel=171 * u.AA)

    np.testing.assert_allclose(
        back.spectral_response.values,
        response.spectral_response.values,
        rtol=1e-12,
    )
    assert u.Unit(back.spectral_response.attrs["units"]) == u.Unit(original_units)


def test_transform_response_units_rescales_without_a_stage_change():
    converted = transform_response_units(_spectral_response(), "erg cm5 / (Angstrom s sr)", channel=171 * u.AA)

    np.testing.assert_allclose(converted.spectral_response, 1e-27)
    assert u.Unit(converted.spectral_response.attrs["units"]) == u.Unit("erg cm5 / (Angstrom s sr)")


def test_transform_response_units_stays_lazy():
    response = _spectral_response().chunk({"wavelength_bin": 1})

    converted = transform_response_units(response, "1e-27 cm5 ph / (Angstrom s)", channel=171 * u.AA)

    assert converted.spectral_response.chunks is not None


def test_transform_response_units_rejects_incompatible_units():
    with pytest.raises(ValueError, match="not convertible"):
        transform_response_units(_spectral_response(), "1e-27 cm5 ph / (Angstrom s K)", channel=171 * u.AA)


def test_transform_response_units_rejects_unknown_channel():
    with pytest.raises(ValueError, match="unsupported MUSE SG channel"):
        transform_response_units(_spectral_response(), "1e-27 cm5 ph / (Angstrom s)", channel=195 * u.AA)


@pytest.mark.parametrize("detector", ["other", None])
def test_transform_response_units_rejects_unknown_detector(detector):
    with pytest.raises(ValueError, match="detector must be"):
        transform_response_units(
            _spectral_response(), "1e-27 cm5 ph / (Angstrom s)", channel=171 * u.AA, detector=detector
        )


@pytest.mark.parametrize(
    ("case", "error", "match"),
    [
        ("missing_variable", ValueError, r"response\.spectral_response is missing"),
        ("missing_wavelength_units", ValueError, r"response\.wavelength_grid must define units"),
    ],
)
def test_transform_response_units_rejects_invalid_inputs(case, error, match):
    response = _spectral_response()
    if case == "missing_variable":
        response = response.drop_vars("spectral_response")
    else:
        response = response.assign_coords(wavelength_grid=response.wavelength_grid.drop_attrs())

    with pytest.raises(error, match=match):
        transform_response_units(response, "1e-27 cm5 ph / (Angstrom s)", channel=171 * u.AA)


def test_transform_response_units_selects_detector_calibration():
    ci_gain = xr.DataArray(
        np.array([20.0, 20.0]) * u.electron / u.DN,
        coords={"channel": [195, 304]},
        dims="channel",
    )
    ci_pair_energy = xr.DataArray(
        np.array([7.3, 7.3]) * u.eV / u.electron,
        coords={"channel": [195, 304]},
        dims="channel",
    )
    defaults = attrs.evolve(DEFAULTS_MUSE, gain_CI=ci_gain, pair_energy_CI=ci_pair_energy)

    target_unit = "1e-27 cm5 DN / (Angstrom s)"
    sg = transform_response_units(_spectral_response(), target_unit, channel=171 * u.AA, instrument_defaults=defaults)
    ci = transform_response_units(
        _spectral_response(), target_unit, channel=195 * u.AA, detector="ci", instrument_defaults=defaults
    )
    # with pair_energy given, the pair-energy table need not hold the channel
    lacking = attrs.evolve(defaults, pair_energy_CI=ci_pair_energy.sel(channel=[195]))
    transform_response_units(
        _spectral_response(),
        target_unit,
        channel=304 * u.AA,
        detector="ci",
        pair_energy=7.3 * u.eV / u.electron,
        instrument_defaults=lacking,
    )

    sg_solid_angle = (defaults.pixel_width_SG * defaults.pixel_height_SG).to_value(u.sr)
    ci_solid_angle = (defaults.pixel_width_CI * defaults.pixel_height_CI).to_value(u.sr)
    sg_pair_energy = defaults.pair_energy_SG.sel(channel=171).data
    sg_gain = defaults.gain_SG.sel(channel=171).data
    expected_ratio = (
        ci_solid_angle
        / sg_solid_angle
        * (sg_pair_energy / (7.3 * u.eV / u.electron)).to_value(u.dimensionless_unscaled)
        * (sg_gain / (20.0 * u.electron / u.DN)).to_value(u.dimensionless_unscaled)
    )
    np.testing.assert_allclose(ci.spectral_response / sg.spectral_response, expected_ratio)
    # without a pair energy given, the channel the pair-energy table lacks is refused
    with pytest.raises(ValueError, match="unsupported MUSE CI channel"):
        transform_response_units(
            _spectral_response(), target_unit, channel=304 * u.AA, detector="ci", instrument_defaults=lacking
        )


def test_transform_response_units_converts_a_response_on_the_detector_at_each_pixel():
    # On two slits and three pixels, every value one, so the result is the conversion factor itself.
    wavelength = [[171.0, 170.6], [171.1, 170.7], [171.2, 170.8]]
    response = xr.Dataset(
        {
            "detector_response": (
                ("line", "slit", "detector_x_pixel"),
                np.ones((2, 2, 3)),
                {"units": "1e-27 cm5 ph / s"},
            )
        },
        coords={
            "detector_wavelength": (("detector_x_pixel", "slit"), wavelength, {"units": "Angstrom"}),
            "gain": ("line", [5.0, 20.0], {"units": "electron / DN"}),
            "pair_energy": ("line", [3.65, 7.3], {"units": "eV / electron"}),
        },
        attrs={"pixel_width": "0.6 arcsec"},
    )

    # without a channel: the calibration is the response's own, line by line
    out = transform_response_units(response, "1e-27 cm5 DN / s", detector="CI")
    # no step to a pixel is taken, so the pixel the response states is not replaced by a default
    assert out.attrs["pixel_width"] == "0.6 arcsec"

    per_line = np.array([3.65 * 5.0, 7.3 * 20.0])[:, None, None]
    expected = _electrons_per_photon(np.transpose(wavelength), 1.0) / per_line
    np.testing.assert_allclose(out.detector_response.values, expected, rtol=1e-12)
    assert u.Unit(out.detector_response.attrs["units"]) == u.Unit("1e-27 cm5 DN / s")
    # an argument comes before the coordinate
    by_argument = transform_response_units(response, "1e-27 cm5 DN / s", gain=8 * u.electron / u.DN)
    np.testing.assert_allclose(
        by_argument.detector_response.values,
        out.detector_response.values * np.array([5.0, 20.0])[:, None, None] / 8,
        rtol=1e-12,
    )
    # and the result states it, so the way back needs no argument
    assert by_argument.gain.values.tolist() == [8.0, 8.0]
    back = transform_response_units(by_argument, "1e-27 cm5 ph / s")
    np.testing.assert_allclose(back.detector_response.values, 1.0, rtol=1e-12)
    # a gain that is not read, as on the way to electrons, replaces nothing
    to_electrons = transform_response_units(response, "1e-27 cm5 electron / s", gain=8 * u.electron / u.DN)
    assert to_electrons.gain.values.tolist() == [5.0, 20.0]
    # a calibration along a dimension the response lacks cannot be read: the one given replaces it as it was used
    one_line = response.isel(line=0, drop=True).assign_coords(gain=response.gain, pair_energy=response.pair_energy)
    given = {"gain": 8 * u.electron / u.DN, "pair_energy": 3.65 * u.eV / u.electron}
    stated = transform_response_units(one_line, "1e-27 cm5 DN / s", **given)
    assert stated.gain.dims == stated.pair_energy.dims == ()
    np.testing.assert_allclose(transform_response_units(stated, "1e-27 cm5 ph / s").detector_response, 1.0, rtol=1e-12)


def test_transform_response_units_refuses_what_it_cannot_convert_on_the_detector():
    on_detector = xr.Dataset(
        {"detector_response": (("line", "detector_x_pixel"), np.ones((2, 3)), {"units": "1e-27 cm5 ph / s"})},
        coords={"detector_wavelength": (("detector_x_pixel", "slit"), np.full((3, 2), 171.0), {"units": "Angstrom"})},
    )
    calibration = {"gain": 8 * u.electron / u.DN, "pair_energy": 3.65 * u.eV / u.electron}

    # summed over its slits, a pixel has no one wavelength: the factor would bring the slits back
    with pytest.raises(ValueError, match=r"lies along \['slit'\], which response.detector_response does not have"):
        transform_response_units(on_detector, "1e-27 cm5 DN / s", **calibration)
    # an imager response is integrated over its band, and its detector wavelength is the channel's
    imager = on_detector.isel(detector_x_pixel=0, slit=0, drop=True).assign_coords(
        detector_wavelength=("line", [171.0, 171.0], {"units": "Angstrom"})
    )
    with pytest.raises(ValueError, match="convert it before"):
        transform_response_units(imager, "1e-27 cm5 DN / s", **calibration)
    # with its bins kept apart it is not: each bin is converted at its own wavelength
    bins = [170.0, 171.0, 172.0]
    in_bins = on_detector.rename(detector_x_pixel="wavelength_bin").assign_coords(
        detector_wavelength=("wavelength_bin", bins, {"units": "Angstrom"})
    )
    out = transform_response_units(in_bins, "1e-27 cm5 DN / s", **calibration)
    np.testing.assert_allclose(out.detector_response.values[0], _electrons_per_photon(bins, 3.65) / 8, rtol=1e-12)


def test_transform_response_units_gives_the_same_after_the_detector_mapping_as_before_it():
    # The mapping samples the response at the pixel centers, here on the wavelength grid.
    grid = 170.0 + 0.1 * np.arange(8)
    response = xr.Dataset(
        {
            "spectral_response": (
                ("line", "wavelength_bin"),
                np.array([np.linspace(1, 2, 8), np.linspace(3, 1, 8)]),
                {"units": "1e-27 cm5 ph / (Angstrom s)"},
            )
        },
        coords={
            "wavelength_grid": ("wavelength_bin", grid, {"units": "Angstrom"}),
            "line_wavelength": ("line", [170.3, 170.5], {"units": "Angstrom"}),
        },
        attrs={"normalization": 1e-27},
    )
    detector = {
        "number_of_slits": 2,
        "dispersion": 0.1 * u.AA / u.pix,
        "pixels_between_slits": 2 * u.pix,
        "detector_x_pixels": 4,
        "wavelength_start": 170.4 * u.AA,
    }
    calibration = {"gain": 8 * u.electron / u.DN, "pair_energy": 3.65 * u.eV / u.electron}

    before = map_response_to_sg_detector(
        transform_response_units(response, "1e-27 cm5 DN / (Angstrom s)", **calibration), **detector
    )
    after = transform_response_units(
        map_response_to_sg_detector(response, **detector), "1e-27 cm5 DN / s", **calibration
    )

    assert u.Unit(before.detector_response.attrs["units"]) == u.Unit(after.detector_response.attrs["units"])
    np.testing.assert_allclose(after.detector_response.values, before.detector_response.values, rtol=1e-12)


def _spectrum(units="ph / s", *, dim="line", channel=(171, 284)):
    # Two lines, three pixels: every value is one, so the result is the conversion factor itself.
    flux = xr.DataArray(np.ones((2, 3)), dims=(dim, "detector_x_pixel"), attrs={"units": units})
    coords = {"line_wavelength": (dim, [171.073, 284.163], {"units": "Angstrom"})}
    if channel is not None:
        coords["channel"] = (dim, list(channel))
    return xr.Dataset({"flux": flux}, coords=coords)


def _electrons_per_photon(wavelength, pair_energy):
    # h c = 12398.42 eV Angstrom
    return (const.h * const.c).to_value(u.eV * u.AA) / np.asarray(wavelength) / pair_energy


def test_transform_flux_units_photons_to_data_numbers_line_by_line():
    spectrum = _spectrum()

    out = transform_flux_units(spectrum, "DN / s", gain=8 * u.electron / u.DN, pair_energy=3.65 * u.eV / u.electron)

    expected = _electrons_per_photon([171.073, 284.163], 3.65) / 8
    np.testing.assert_allclose(out.flux.values, np.repeat(expected[:, None], 3, axis=1), rtol=1e-12)
    assert u.Unit(out.flux.attrs["units"]) == u.DN / u.s
    assert spectrum.flux.attrs["units"] == "ph / s"  # the input is untouched
    assert out.attrs["history"][-1].startswith("transform_flux_units(")


def test_transform_flux_units_prefers_the_calibration_coordinates_of_the_spectrum():
    spectrum = _spectrum().assign_coords(
        gain=("line", [5.0, 20.0], {"units": "electron / DN"}),
        pair_energy=("line", [7.3, 7.3], {"units": "eV / electron"}),
    )

    out = transform_flux_units(spectrum, "DN / s")

    expected = _electrons_per_photon([171.073, 284.163], 7.3) / np.array([5.0, 20.0])
    np.testing.assert_allclose(out.flux.isel(detector_x_pixel=0).values, expected, rtol=1e-12)
    # the argument comes before the coordinate
    by_argument = transform_flux_units(spectrum, "DN / s", gain=8 * u.electron / u.DN)
    np.testing.assert_allclose(by_argument.flux.values, out.flux.values * np.array([[5.0], [20.0]]) / 8, rtol=1e-12)
    # and the result states it, so the way back needs no argument
    assert by_argument.gain.values.tolist() == [8.0, 8.0]
    np.testing.assert_allclose(
        transform_flux_units(by_argument, "ph / s").flux.values, spectrum.flux.values, rtol=1e-12
    )


def test_transform_flux_units_converts_pixel_by_pixel_at_the_detector_wavelength():
    # Summed over lines of different wavelengths, the first channel has no line wavelength: its pixels have theirs.
    wavelength = [[170.9, 171.0, 171.1], [170.5, 170.6, 170.7]]
    spectrum = xr.Dataset(
        {"flux": (("channel", "slit", "detector_x_pixel"), np.ones((2, 2, 3)), {"units": "ph / s"})},
        coords={
            "channel": [171, 284],
            "line_wavelength": ("channel", [np.nan, 284.163], {"units": "Angstrom"}),
            "detector_wavelength": (("slit", "detector_x_pixel"), wavelength, {"units": "Angstrom"}),
            "gain": ("channel", [5.0, 20.0], {"units": "electron / DN"}),
        },
    )
    pair_energy = 3.65 * u.eV / u.electron

    out = transform_flux_units(spectrum, "DN / s", wavelength="detector_wavelength", pair_energy=pair_energy)

    # the gain of each channel at the wavelength of each pixel: the two are paired by dimension
    expected = _electrons_per_photon(wavelength, 3.65) / np.array([5.0, 20.0])[:, None, None]
    assert out.flux.dims == spectrum.flux.dims
    np.testing.assert_allclose(out.flux.values, expected, rtol=1e-12)
    with pytest.raises(ValueError, match="have no line wavelength"):
        transform_flux_units(spectrum, "DN / s", pair_energy=pair_energy)


def test_transform_flux_units_round_trips():
    spectrum = _spectrum()

    back = transform_flux_units(transform_flux_units(spectrum, "DN / s"), "ph / s")

    np.testing.assert_allclose(back.flux.values, spectrum.flux.values, rtol=1e-12)
    assert u.Unit(back.flux.attrs["units"]) == u.ph / u.s


def test_transform_flux_units_electrons_to_data_numbers_needs_only_the_gain():
    # Electrons to DN needs no pair energy or line wavelength; / s to / min converts alongside.
    spectrum = _spectrum("electron / s", channel=None)
    spectrum = spectrum.assign_coords(line_wavelength=spectrum.line_wavelength * np.nan)
    out = transform_flux_units(spectrum, "DN / min", gain=4 * u.electron / u.DN)

    np.testing.assert_allclose(out.flux.values, 60 / 4)


def test_transform_flux_units_works_along_channel():
    spectrum = _spectrum(dim="channel", channel=None).assign_coords(channel=[171, 284])
    out = transform_flux_units(spectrum, "electron / s")

    pair_energy = DEFAULTS_MUSE.pair_energy_SG.sel(channel=[171, 284]).values
    np.testing.assert_allclose(
        out.flux.isel(detector_x_pixel=0).values, _electrons_per_photon([171.073, 284.163], pair_energy), rtol=1e-12
    )


def test_transform_flux_units_selects_the_detector_calibration():
    ci_gain = xr.DataArray(np.array([2.0, 4.0]) * u.electron / u.DN, coords={"channel": [195, 304]}, dims="channel")
    spectrum = _spectrum(channel=(195, 304))

    out = transform_flux_units(
        spectrum, "DN / s", detector="ci", instrument_defaults=attrs.evolve(DEFAULTS_MUSE, gain_CI=ci_gain)
    )

    pair_energy = DEFAULTS_MUSE.pair_energy_CI.sel(channel=[195, 304]).values
    np.testing.assert_allclose(
        out.flux.isel(detector_x_pixel=0).values,
        _electrons_per_photon([171.073, 284.163], pair_energy) / [2, 4],
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="unsupported MUSE SG channel among"):
        transform_flux_units(spectrum, "DN / s")


@pytest.mark.parametrize(
    ("spectrum", "new_units", "kwargs", "match"),
    [
        (_spectrum(), "DN", {}, "are not convertible to DN along the detector chain"),
        (_spectrum(channel=None), "DN / s", {}, "no channel coordinate"),
        (_spectrum(), "DN / s", {"detector": "XX"}, "detector must be 'SG' or 'CI'"),
        (_spectrum().assign(flux=_spectrum().flux.assign_attrs(units=None)), "DN / s", {}, "spectrum.flux"),
        (_spectrum().drop_vars("line_wavelength"), "DN / s", {}, "line_wavelength"),
        (_spectrum().isel(line=0), "DN / s", {}, "must lie along dimensions"),
        (_spectrum(), "DN / s", {"wavelength": "detector_wavelength"}, "detector_wavelength is missing"),
        (
            # with the slits summed, the wavelengths of the pixels are no longer those of the flux
            _spectrum().assign_coords(detector_wavelength=("slit", [171.0, 170.6], {"units": "Angstrom"})),
            "DN / s",
            {"wavelength": "detector_wavelength"},
            "must lie along dimensions",
        ),
        (
            # a calibration on a dimension the flux lacks would add that dimension to it
            _spectrum().assign_coords(gain=("slit", [5.0, 20.0], {"units": "electron / DN"})),
            "DN / s",
            {},
            "which spectrum.flux does not have",
        ),
        (_spectrum(), "DN / s", {"gain": 0 * u.electron / u.DN}, "gain must be finite and positive"),
        (
            _spectrum().assign_coords(line_wavelength=("line", [171.073, np.nan], {"units": "Angstrom"})),
            "DN / s",
            {},
            "have no line wavelength",
        ),
    ],
)
def test_transform_flux_units_rejects_invalid_inputs(spectrum, new_units, kwargs, match):
    with pytest.raises(ValueError, match=match):
        transform_flux_units(spectrum, new_units, **kwargs)
