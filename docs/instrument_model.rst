.. _instrument-model:

****************
Instrument model
****************

.. note::

    This page follows the structure of the `ECLIPSE instrument-model page <https://eclipse.readthedocs.io/en/stable/instrument-model/>`__ :cite:p:`mckevitt_2026`.

``muse`` synthesizes a MUSE observation by following the light from the solar plasma through the instrument's optical path to the detector pixels.
The plasma is a Velocity-Differential Emission Measure (VDEM), the emission of each spectral line is a contribution function, and the instrument is a response that turns them into photons, electrons and data numbers (DN).
`muse.instrument.generate_sg_responses`, `muse.instrument.generate_sg_continuum_responses` and `muse.instrument.generate_ci_responses` run the response steps below for each effective-area file and save the results, the spectrograph (SG) ones in photons.

Each step names the fields of `~muse.variables.DEFAULTS_MUSE` it uses; `~muse.variables_schema.InstrumentDefaults` describes each field.
In the response generators, the ``pixel_width``, ``pixel_height``, ``gain`` and ``pair_energy`` attributes of an effective-area file override ``instrument_defaults``.

.. warning::

    The instrument values in `~muse.variables.DEFAULTS_MUSE` are provisional until they are published in a MUSE instrument paper.

The plasma
==========

A VDEM holds the column emission measure along each line of sight, in bins of temperature (``logT``) and line-of-sight velocity (``doppler_velocity``).
`muse.synthesis.create_simple_vdem` makes one from a simulation.
`muse.transforms.match_fov` resamples it to the SG pixels and the width of a raster.
`muse.transforms.reshape_x_to_slit_step` splits its x axis into the slit and the raster step that observe each column.

Fields: ``pixel_width_SG``, ``pixel_height_SG``, ``number_of_slits_SG``, ``steps_per_raster_SG``.

The spectral lines
==================

`muse.instrument.create_fiasco_line_list` or `muse.instrument.create_chianti_line_list` computes the contribution function :math:`G(T)` of every transition in a wavelength range from the CHIANTI atomic database :cite:p:`dere_1997,dufresne_2024`.
:math:`G(T)` is the power a transition emits per unit emission measure and per steradian, for one set of element abundances, on a grid of temperatures at given pressures or densities.
`muse.instrument.load_or_create_line_list` caches the line list.
`muse.instrument.generate_sg_responses` keeps the main lines of each SG channel and sums the brightest other lines of its waveband into one ``contaminants`` line.

Fields: ``main_lines_by_channel_SG``.

The spectral response
=====================

`muse.instrument.create_spectral_response` turns each transition into a Gaussian in wavelength whose area is its :math:`G(T)`, centered on its wavelength Doppler-shifted by each velocity.
The width adds in quadrature the thermal width of the element at each temperature, the instrumental width and, if given, a nonthermal width.
Each wavelength bin holds the Gaussian averaged over the bin, so a line keeps its area on any grid that covers it.
The Gaussian is multiplied by the effective area: a curve from `muse.instrument.create_effective_area`, taken at the shifted center of each line, or one area for the whole waveband.
`muse.instrument.generate_sg_responses` puts an SG channel on a grid of fixed steps across its waveband, whose half-width is a first-order value divided by the spectral order of the channel.

Fields: ``instrumental_fwhm_SG``, ``waveband_half_width_SG``, ``channel_spectral_order_SG``, ``wavelength_step_SG``, and ``main_line_effective_area_SG``, to pass as that one area.

The spectrograph detector
=========================

In each channel, the SG disperses the light of all its slits onto the same detector pixels.
`muse.instrument.map_response_to_sg_detector` samples the response of each slit at the wavelength of each pixel center and multiplies it by the dispersion, so per Angstrom becomes per pixel.
A line narrower than about a pixel is not resolved accurately.
Pixel zero of slit zero is at the start wavelength of the channel.
The dispersion is the spectral separation of adjacent slits divided by the pixels between them, and each slit's spectrum starts that many pixels after the one before.

Fields: ``number_of_slits_SG``, ``pixels_between_slits_SG``, ``spectral_slit_separation_SG`` (at the spectral order of the channel), ``detector_x_pixels_SG``, ``wavelength_start_SG``, and the channels of ``channel_spectral_order_SG``.

Photons, electrons and DN
=========================

`muse.instrument.transform_response_units` converts a response along the chain energy, photons, electrons, DN.
A photon gives one electron for each pair energy it carries, and the gain turns electrons into DN.
The function also turns per steradian into per pixel with the solid angle of a pixel, and works before or after the spectrograph mapping.
`muse.instrument.transform_flux_units` converts a synthesized spectrum between photons, electrons and DN.
Convert before `muse.synthesis.sum_lines_per_channel`, as a channel of lines at different wavelengths has no single photon energy.

Fields: ``pixel_width_SG``, ``pixel_height_SG``, ``pair_energy_SG``, ``gain_SG``, and their ``_CI`` counterparts for the context imager.

The context imager
==================

For a context imager (CI) channel, `muse.instrument.generate_ci_responses` builds the spectral response of the brightest lines and, by default, of the continuum (`muse.instrument.create_continuum_response`).
It uses the effective-area curve of the channel and wavelength bins of constant velocity width.
It converts the response to DN before `muse.instrument.map_response_to_ci_detector` integrates it over wavelength, since each wavelength has its own photon energy.
The imager response keeps the lines and each continuum component (free-free, free-bound, two-photon) as separate entries along ``line``.
The imager has no spectral axis, so the synthesis gives the flux of one CI pixel at each VDEM pixel, for each entry.
For the image of the band, synthesize every entry and add them with `muse.synthesis.sum_lines_per_channel`; the response summed over ``line`` cannot be synthesized, as it has lost its ``line_wavelength``.
With the continuum the synthesis holds four entries until that sum, four times the size of one.
For a MUSE CI image, pass the CI pixel sizes to `muse.transforms.match_fov`.

.. code-block:: python

    from muse.transforms import match_fov
    from muse.variables import DEFAULTS_MUSE

    vdem = match_fov(
        vdem,
        pixel_width=DEFAULTS_MUSE.pixel_width_CI,
        pixel_height=DEFAULTS_MUSE.pixel_height_CI,
        extent="keep",
    )

Fields: ``pixel_width_CI``, ``pixel_height_CI``, ``pair_energy_CI``, ``gain_CI``, and ``main_line_effective_area_CI``, to pass to `muse.instrument.create_spectral_response` as one area.

The synthesis
=============

`muse.synthesis.vdem_synthesis` multiplies the VDEM by the response and sums over temperature, velocity and, for the SG, the slits, whose spectra overlap on the detector.
A VDEM and a response in photons give photons per second in each pixel.
If the grids differ, call `muse.instrument.align_response_and_vdem` first: it puts the response on the temperature and velocity grids of the VDEM and cuts both to their overlap.
`muse.synthesis.sum_lines_per_channel` adds the lines of each channel, which fall on the same pixels.
`muse.synthesis.apply_exposure_time` multiplies the rate by an exposure time to give the counts of one exposure.

No field of `~muse.variables.DEFAULTS_MUSE` enters this step; the exposure time is an argument.

Not modeled
===========

These steps do not model the point spread function, diffraction, noise or detector effects, such as cosmic rays.
These are being worked on.
