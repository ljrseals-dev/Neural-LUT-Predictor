"""Validated RGB 3D LUT, trilinear sampling, and .cube interchange."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

SIZES = (17, 33, 65)

@dataclass(frozen=True)
class LUT3D:
    """Cubic table indexed as table[R, G, B, output_channel]."""
    table: np.ndarray
    domain_min: tuple = (0.0, 0.0, 0.0)
    domain_max: tuple = (1.0, 1.0, 1.0)

    def __post_init__(self):
        array = np.asarray(self.table, dtype=np.float32)
        if (array.ndim != 4 or array.shape[0] not in SIZES
                or array.shape[:3] != (array.shape[0],) * 3 or array.shape[3] != 3):
            raise ValueError("table must be NxNxNx3 with N in 17, 33, or 65")
        if not np.isfinite(array).all():
            raise ValueError("LUT values must be finite")
        low = np.asarray(self.domain_min, dtype=np.float64)
        high = np.asarray(self.domain_max, dtype=np.float64)
        if (low.shape != (3,) or high.shape != (3,) or not np.isfinite(low).all()
                or not np.isfinite(high).all() or np.any(high <= low)):
            raise ValueError("domain bounds must be finite RGB triples with max > min")
        object.__setattr__(self, "table", array.copy())
        object.__setattr__(self, "domain_min", tuple(float(x) for x in low))
        object.__setattr__(self, "domain_max", tuple(float(x) for x in high))

    @property
    def size(self):
        return int(self.table.shape[0])

    def to_cube(self, path):
        """Write a .cube file in conventional red-fastest order."""
        with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
            stream.write('TITLE "lut-predictor RGB LUT"\n')
            stream.write(f"LUT_3D_SIZE {self.size}\n")
            stream.write("DOMAIN_MIN " + " ".join(map(str, self.domain_min)) + "\n")
            stream.write("DOMAIN_MAX " + " ".join(map(str, self.domain_max)) + "\n")
            for blue in range(self.size):
                for green in range(self.size):
                    stream.writelines(
                        "{:.9g} {:.9g} {:.9g}\n".format(*self.table[red, green, blue])
                        for red in range(self.size)
                    )

    @classmethod
    def from_cube(cls, path):
        """Parse a 3D .cube file; reject unsupported directives and mixed 1D/3D LUTs."""
        size, rows = None, []
        domain_min, domain_max = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            directive = parts[0].upper()
            if directive == "TITLE":
                continue
            if directive == "LUT_1D_SIZE" or directive.startswith("LUT_1D_"):
                raise ValueError(f"1D or mixed LUT directive unsupported at line {line_number}")
            if directive == "LUT_3D_SIZE":
                if len(parts) != 2 or size is not None:
                    raise ValueError(f"invalid or duplicate LUT_3D_SIZE at line {line_number}")
                try:
                    size = int(parts[1])
                except ValueError as error:
                    raise ValueError(f"invalid LUT size at line {line_number}") from error
                continue
            if directive in {"DOMAIN_MIN", "DOMAIN_MAX"}:
                if len(parts) != 4:
                    raise ValueError(f"invalid {directive} at line {line_number}")
                try:
                    values = tuple(float(value) for value in parts[1:])
                except ValueError as error:
                    raise ValueError(f"invalid domain at line {line_number}") from error
                if directive == "DOMAIN_MIN":
                    domain_min = values
                else:
                    domain_max = values
                continue
            if directive.isalpha() or directive.startswith("LUT_"):
                raise ValueError(f"unsupported .cube directive {directive!r} at line {line_number}")
            if len(parts) != 3:
                raise ValueError(f"malformed LUT row at line {line_number}")
            try:
                row = [float(value) for value in parts]
            except ValueError as error:
                raise ValueError(f"non-numeric LUT row at line {line_number}") from error
            if not np.isfinite(row).all():
                raise ValueError(f"non-finite LUT row at line {line_number}")
            rows.append(row)
        if size not in SIZES:
            raise ValueError("LUT_3D_SIZE must be 17, 33, or 65")
        if len(rows) != size ** 3:
            raise ValueError(f"expected {size ** 3} LUT entries, found {len(rows)}")
        # .cube ordering enumerates red fastest, then green, then blue.
        table = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3).transpose(2, 1, 0, 3)
        return cls(table, domain_min, domain_max)


def identity_lut(size=33):
    if size not in SIZES:
        raise ValueError("size must be 17, 33, or 65")
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    red, green, blue = np.meshgrid(axis, axis, axis, indexing="ij")
    return LUT3D(np.stack((red, green, blue), axis=-1))


def apply_lut(image, lut):
    """Apply a LUT to (...,3) RGB values. Values exactly 1.0 are boundary-safe."""
    values = np.asarray(image, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("image must contain finite RGB values")
    low = np.asarray(lut.domain_min, dtype=np.float32)
    span = np.asarray(lut.domain_max, dtype=np.float32) - low
    position = np.clip((values - low) / span, 0.0, 1.0) * (lut.size - 1)
    lower = np.floor(position).astype(np.intp)
    upper = np.minimum(lower + 1, lut.size - 1)
    fraction = position - lower
    output = np.zeros_like(position)
    for rh in (False, True):
        ri = upper[..., 0] if rh else lower[..., 0]
        rw = fraction[..., 0] if rh else 1.0 - fraction[..., 0]
        for gh in (False, True):
            gi = upper[..., 1] if gh else lower[..., 1]
            gw = fraction[..., 1] if gh else 1.0 - fraction[..., 1]
            for bh in (False, True):
                bi = upper[..., 2] if bh else lower[..., 2]
                bw = fraction[..., 2] if bh else 1.0 - fraction[..., 2]
                output += lut.table[ri, gi, bi] * (rw * gw * bw)[..., None]
    return output
