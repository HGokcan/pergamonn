"""The long-range terms (DFT-D3 and Coulomb) of the aimnet2_pt models.

An AIMNet2 ``.pt`` file holds neither term: ``AIMNet2Calculator`` (the aimnet package) adds
them from the model metadata, with its own defaults -- DFT-D3 cut off at 15 A with a taper from
12 A (``smoothing_fraction`` 0.2), and long-range Coulomb ``simple`` (every pair) when there is
no periodic cell. A 15 A cutoff does not cancel in an interaction energy over a pocket wider
than that (the three systems of E(PL) - E(P) - E(L) truncate differently), so PERGAMONN asks
for the full dispersion sum by default.

Three settings, in every calculation type that loads a model:

    gas_d3_range            full (default: no cutoff) | default (aimnet's 15 A)
    gas_smoothing_fraction  taper width as a fraction of the cutoff; 0.0 (default): none
    gas_lr_coulomb          simple (default) | dsf | ewald | pme

``resolve_long_range()`` validates them and returns the ``(cutoff, smoothing, method)`` tuple
that ``load_engrad_fn(..., long_range=...)`` takes. The terms of a ``.jpt`` model are inside
the model file (engine aimnet2_jpt / aimnet2_jpt_nb) and of ANI there are none, so for those
the settings cannot be applied: the tuple is ``None`` and a warning says so.
"""
from pergamonn.mlip import registry as mlip_registry
from pergamonn.mlip.engrad import AIMNET_D3_CUTOFF, FULL_D3_CUTOFF, LR_COULOMB_METHODS

# the YAML keys, with the defaults every calculation type starts from
LONG_RANGE_KEYS = ('gas_d3_range', 'gas_smoothing_fraction', 'gas_lr_coulomb')
DEFAULT_D3_RANGE = 'full'          # the full D3 sum, no cutoff and no taper
DEFAULT_SMOOTHING = 0.0            # no taper
DEFAULT_LR_COULOMB = 'simple'      # every pair; the right one without periodic boundaries
D3_RANGES = ('full', 'default')
# the engine whose long-range terms are added by aimnet and can therefore be configured
CONFIGURABLE_ENGINE = 'aimnet2_pt'


def model_engine(key):
    """Engine of a registry model ('aimnet2_pt', 'aimnet2_jpt', 'ani', ...), None if unknown."""
    try:
        return mlip_registry.resolve(str(key)).engine
    except Exception:              # noqa: BLE001 -- a file path, or a name outside the registry
        return None


def resolve_long_range(s, model_keys=(), err=ValueError):
    """Validate and normalize gas_d3_range / gas_smoothing_fraction / gas_lr_coulomb on the
    settings object s, and return the (cutoff, smoothing, method) tuple for load_engrad_fn.

    model_keys: the registry names the settings would be applied to. When none of them is an
    aimnet2_pt model there is nothing to configure: a warning is appended to s.warnings and
    None is returned, so the models keep whatever their files contain."""
    rng = str(getattr(s, 'gas_d3_range', DEFAULT_D3_RANGE)).strip().lower()
    if rng not in D3_RANGES:
        raise err(f"gas_d3_range must be 'full' (the whole sum, no cutoff) or 'default' "
                  f"(aimnet's {AIMNET_D3_CUTOFF:g} A cutoff), got {s.gas_d3_range!r}")
    s.gas_d3_range = rng
    method = str(getattr(s, 'gas_lr_coulomb', DEFAULT_LR_COULOMB)).strip().lower()
    if method not in LR_COULOMB_METHODS:
        raise err(f'gas_lr_coulomb must be one of {", ".join(LR_COULOMB_METHODS)}, got '
                  f'{s.gas_lr_coulomb!r} (simple: every pair, for systems without a periodic '
                  f'cell)')
    s.gas_lr_coulomb = method
    try:
        frac = float(getattr(s, 'gas_smoothing_fraction', DEFAULT_SMOOTHING))
    except (TypeError, ValueError):
        raise err(f'gas_smoothing_fraction must be a number, got '
                  f'{s.gas_smoothing_fraction!r}') from None
    if not 0.0 <= frac < 1.0:
        raise err(f'gas_smoothing_fraction must be >= 0 and < 1 (the taper runs from '
                  f'cutoff * (1 - fraction) to the cutoff), got {frac}')
    s.gas_smoothing_fraction = frac
    keys = [k for k in model_keys if k]
    if keys and not any(model_engine(k) == CONFIGURABLE_ENGINE for k in keys):
        # nothing to configure. Only say so when the user asked for something other than the
        # defaults: a run that never mentions these keys should not be warned about them
        if (rng, frac, method) != (DEFAULT_D3_RANGE, DEFAULT_SMOOTHING, DEFAULT_LR_COULOMB):
            s.warnings.append(
                f'{", ".join(LONG_RANGE_KEYS)} apply to the AIMNet2 .pt models, whose D3 and '
                f'Coulomb terms are added by aimnet; {", ".join(sorted(set(map(str, keys))))} '
                f'carry their long-range terms in the model file, so the settings are ignored')
        return None
    cutoff = FULL_D3_CUTOFF if rng == 'full' else AIMNET_D3_CUTOFF
    return (cutoff, frac, method)


def long_range_text(s, options):
    """One line for the settings section of the log."""
    if not options:
        return 'inside the model file (not set by PERGAMONN)'
    cutoff, frac, method = options
    d3 = ('the whole sum, no cutoff' if s.gas_d3_range == 'full'
          else f'cutoff {cutoff:g} A (aimnet default)')
    taper = ('no taper' if not frac else
             f'tapered from {cutoff * (1.0 - frac):g} A (smoothing fraction {frac:g})')
    return f'D3 {d3}, {taper}; long-range Coulomb {method}'


def long_range_block(s, options):
    """The results-file block: the same keys whatever was selected, None when nothing was set."""
    return {'gas_d3_range': s.gas_d3_range if options else None,
            'gas_d3_cutoff_A': options[0] if options else None,
            'gas_smoothing_fraction': options[1] if options else None,
            'gas_lr_coulomb': options[2] if options else None}


__all__ = ['LONG_RANGE_KEYS', 'DEFAULT_D3_RANGE', 'DEFAULT_SMOOTHING', 'DEFAULT_LR_COULOMB',
           'D3_RANGES', 'model_engine', 'resolve_long_range', 'long_range_text',
           'long_range_block']
