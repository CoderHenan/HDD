"""Large-scale UMa access loss, not a full fading/channel simulator.

3GPP TR 38.901 v14.2.0, Tables 7.4.1-1 and 7.4.2-1. This implementation
uses the reference heights (25 m BS, 1.5 m vehicle antenna), h_E = 1 m.
"""

import math


def uma_los_probability(distance_m):
    if not math.isfinite(distance_m) or distance_m < 0:
        raise ValueError('Invalid horizontal distance')
    if distance_m <= 18:
        return 1.0
    return 18/distance_m*(1-math.exp(-distance_m/63)) + math.exp(-distance_m/63)


def uma_pathloss_db(distance_m, carrier_ghz, line_of_sight):
    if not math.isfinite(distance_m) or not 0 <= distance_m <= 5000:
        raise ValueError('UMa horizontal distance must be within 0..5000 m')
    if not math.isfinite(carrier_ghz) or not 0.5 <= carrier_ghz <= 100:
        raise ValueError('Carrier must be within 0.5..100 GHz')
    # Clamp the near field to the standard's 10 m minimum distance.
    d2d = max(10.0, distance_m)
    d3d = math.hypot(d2d, 25.0-1.5)
    breakpoint = 4*(25.0-1)*(1.5-1)*carrier_ghz*1e9/3e8
    if d2d <= breakpoint:
        los = 28 + 22*math.log10(d3d) + 20*math.log10(carrier_ghz)
    else:
        los = (28 + 40*math.log10(d3d) + 20*math.log10(carrier_ghz)
               - 9*math.log10(breakpoint**2+(25.0-1.5)**2))
    nlos = 13.54 + 39.08*math.log10(d3d) + 20*math.log10(carrier_ghz)
    return los if line_of_sight else max(los, nlos)
