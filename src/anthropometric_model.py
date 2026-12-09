"""de Leva (1996), Table 4, p. 1228; coefficients are not fitted to MediaPipe."""
from dataclasses import dataclass

REFERENCE = 'de Leva (1996), J Biomech 29(9):1223–1230, Table 4; doi:10.1016/0021-9290(95)00178-6'
SOURCE = 'https://web.archive.org/web/20211009074208id_/http://bipop.inrialpes.fr/software/private/deleva.pdf'


@dataclass(frozen=True)
class Segment:
    name: str
    mass_fraction: float
    fraction_from_origin: float
    origin_ids: tuple[int, ...]
    distal_ids: tuple[int, ...]
    source_endpoints: str


# Unilateral rows use both sides independently. Endpoint equivalences are approximate:
# eye midpoint → shoulder midpoint for VERT→CERV; index point for DAC3;
# foot-index point for toe tip; BlazePose joint centers are also estimates.
# Columns: source mass percent F/M, source COM percent F/M.
_CENTRAL = (
    ('head', (6.68, 6.94), (48.41, 50.02), (2, 5), (11, 12), 'VERT→CERV'),
    ('trunk', (42.57, 43.46), (37.82, 43.10), (11, 12), (23, 24), 'MIDS→MIDH'),
)
_PAIRED = (
    ('upper_arm', (2.55, 2.71), (57.54, 57.72), 11, 13, 'SJC→EJC'),
    ('forearm', (1.38, 1.62), (45.59, 45.74), 13, 15, 'EJC→WJC'),
    ('hand', (.56, .61), (34.27, 36.24), 15, 19, 'WJC→DAC3'),
    ('thigh', (14.78, 14.16), (36.12, 40.95), 23, 25, 'HJC→KJC'),
    ('shank', (4.81, 4.33), (43.52, 43.95), 25, 27, 'KJC→AJC'),
    ('foot', (1.29, 1.37), (40.14, 44.15), 29, 31, 'HEEL→TTIP'),
)
MODELS = ('de_leva_female', 'de_leva_male')


def segment_model(model: str) -> tuple[Segment, ...]:
    if model not in MODELS:
        raise ValueError('Unknown anthropometric model.')
    i = MODELS.index(model)
    rows = [* _CENTRAL, *((f'{side}_{name}', mass, frac, (start + offset,), (end + offset,), endpoints)
                          for offset, side in enumerate(('left', 'right'))
                          for name, mass, frac, start, end, endpoints in _PAIRED)]
    # Fixed table-rounding correction (F sums to 99.99%); never renormalize missing mass.
    total = sum(row[1][i] for row in rows)
    return tuple(Segment(name, mass[i] / total, frac[i] / 100, start, end, endpoints)
                 for name, mass, frac, start, end, endpoints in rows)
