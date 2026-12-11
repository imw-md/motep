"""Tests for IO."""

import pathlib

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

import motep.io
from motep.io.mlip.cfg import read_cfg, write_cfg
from motep.train.trainer import read_images


def test_read_path(data_path: pathlib.Path) -> None:
    """Test if the `pathlib.Path` object can be read directly."""
    molecule = 762
    path = data_path / f"original/molecules/{molecule}/training.cfg"
    read_cfg(path)


def test_index(data_path: pathlib.Path) -> None:
    """Test if `read_cfg` can accept a flexible `index`."""
    molecule = 762
    path = data_path / f"original/molecules/{molecule}/training.cfg"
    images = read_cfg(path, index="0:2")
    assert len(images) == 2


def test_parse_filename(data_path: pathlib.Path) -> None:
    """Test if the ASE at-mark syntax works."""
    molecule = 762
    path = data_path / f"original/molecules/{molecule}/training.cfg"
    images = motep.io.read(str(path) + "@0")
    assert len(images) == 1
    images = motep.io.read(str(path) + "@0:2")
    assert len(images) == 2


def test_read_multiple_files(data_path: pathlib.Path) -> None:
    """Test if multiple files can be read."""
    configurations = []
    for molecule in [762, 291]:
        path = data_path / f"original/molecules/{molecule}/training.cfg"
        configurations.append(str(path))
    n_ref = sum(len(read_cfg(_, index=":")) for _ in configurations)
    assert len(read_images(configurations)) == n_ref


def test_read_ase_file(data_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Test if the ASE-recognized file can be read."""
    molecule = 762
    path = data_path / f"original/molecules/{molecule}/training.cfg"
    atoms = read_cfg(path)
    fd = tmp_path / "test.xyz"
    atoms.write(fd)
    assert motep.io.read(fd)


def test_read_mgrad_sign(tmp_path: pathlib.Path) -> None:
    """`en_der_m*` is `-dE/dm`; reading must flip the sign to the `+dE/dm` convention.

    The MLIP `.cfg` format stores the negative of the energy derivative with
    respect to the magnetic moment, whereas `mgrad` is `+dE/dm` internally.
    """
    en_der_mx = [0.25, -0.5, 1.0]
    lines = [
        "BEGIN_CFG",
        " Size",
        f"    {len(en_der_mx)}",
        " AtomData:  id type  cartes_x cartes_y cartes_z  en_der_mx en_der_my en_der_mz",
    ]
    for i, value in enumerate(en_der_mx, start=1):
        lines.append(f"  {i}  0  0.0 0.0 {float(i)}  {value} 0.0 0.0")
    lines.append("END_CFG")
    path = tmp_path / "mgrad.cfg"
    path.write_text("\n".join(lines) + "\n")

    atoms = read_cfg(path)
    # Only `en_der_mx` is non-zero, so `mgrad` collapses to a 1-D array.
    np.testing.assert_allclose(atoms.calc.results["mgrad"], -np.array(en_der_mx))


def test_roundtrip_magmoms(data_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """`write_cfg` must round-trip the per-atom magnetic moments."""
    path = data_path / "original/mag/mag.cfg"
    atoms_ref = read_cfg(path)
    assert "magmoms" in atoms_ref.calc.results

    fd = tmp_path / "test.cfg"
    write_cfg(fd, atoms_ref)
    atoms = read_cfg(fd)

    np.testing.assert_allclose(
        atoms.calc.results["magmoms"],
        atoms_ref.calc.results["magmoms"],
    )


def test_roundtrip_mgrad(tmp_path: pathlib.Path) -> None:
    """`write_cfg` must round-trip `mgrad`, restoring the `en_der_m*` sign flip."""
    en_der_mx = [0.25, -0.5, 1.0]
    lines = [
        "BEGIN_CFG",
        " Size",
        f"    {len(en_der_mx)}",
        " AtomData:  id type  cartes_x cartes_y cartes_z  en_der_mx en_der_my en_der_mz",
    ]
    for i, value in enumerate(en_der_mx, start=1):
        lines.append(f"  {i}  0  0.0 0.0 {float(i)}  {value} 0.0 0.0")
    lines.append("END_CFG")
    src = tmp_path / "mgrad.cfg"
    src.write_text("\n".join(lines) + "\n")

    atoms_ref = read_cfg(src)
    fd = tmp_path / "test.cfg"
    write_cfg(fd, atoms_ref)
    atoms = read_cfg(fd)

    np.testing.assert_allclose(
        atoms.calc.results["mgrad"],
        atoms_ref.calc.results["mgrad"],
    )
    # The written `en_der_mx` column must again be `-mgrad`.
    np.testing.assert_allclose(atoms.calc.results["mgrad"], -np.array(en_der_mx))


def test_write_fixed_moments_with_mgrad(tmp_path: pathlib.Path) -> None:
    """Fixed moments, kept only as initial moments, are written with ``mgrad``."""
    atoms = Atoms("Fe3", positions=[[0, 0, 0], [2, 0, 0], [4, 0, 0]])
    atoms.set_initial_magnetic_moments([1.0, -2.0, 2.5])
    atoms.calc = SinglePointCalculator(atoms, energy=0.0)
    atoms.calc.results["mgrad"] = np.ones(3)
    write_cfg(tmp_path / "fixed.cfg", atoms)
    back = read_cfg(tmp_path / "fixed.cfg")
    np.testing.assert_allclose(back.calc.results["magmoms"], [1.0, -2.0, 2.5])


def test_roundtrip(data_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Test if `write_cfg` works as expected."""
    level = 10
    path = data_path / f"fitting/crystals/multi/{level:02d}/out.cfg"
    atoms_ref = read_cfg(path)
    atoms_ref.calc.results.pop("free_energy")
    fd = tmp_path / "test.cfg"
    write_cfg(fd, atoms_ref)
    atoms = read_cfg(fd)
    assert atoms == atoms_ref
    assert atoms.info == atoms_ref.info
    for k, v in atoms_ref.calc.results.items():
        assert np.all(atoms.calc.results[k] == v)
