import pytest

from muse.tests.helpers import fake_response, fake_vdem
from muse.transforms.transforms import reshape_x_to_slit_step


@pytest.fixture(scope="session")
def response():
    return fake_response()


@pytest.fixture
def raster(vdem):
    # Function-scoped: tests del attrs on the result, which must not leak across tests.
    return reshape_x_to_slit_step(vdem)


@pytest.fixture(scope="session")
def vdem():
    return fake_vdem()


@pytest.fixture(scope="session")
def vdem_offgrid(vdem):
    # Twice the MUSE pixel size, so match_fov must resample.
    return vdem.assign_coords(
        x=("x", vdem.x.values * 2.0, {"units": "arcsec"}), y=("y", vdem.y.values * 2.0, {"units": "arcsec"})
    )
