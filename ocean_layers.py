# ocean_layers.py
# Samundar ki 7 layers aur har depth par paani ki halat (pressure, temperature, density, current)

import numpy as np

# (name, top_m, bottom_m, temp_top_C, temp_bottom_C)
LAYERS = [
    ("1 Surface",      0,     50,    28.0, 26.0),
    ("2 Reef Zone",    50,    200,   26.0, 18.0),
    ("3 Twilight",     200,   1000,  18.0, 5.0),
    ("4 Midnight",     1000,  4000,  5.0,  2.0),
    ("5 Abyssal",      4000,  6000,  2.0,  1.5),
    ("6 Upper Hadal",  6000,  8000,  1.5,  1.8),
    ("7 Trench",       8000,  11000, 1.8,  2.5),
]

MAX_DEPTH = LAYERS[-1][2]


def ocean_state(depth):
    """Di gayi depth (meter) par paani ki halat wapas karta hai."""
    depth = float(np.clip(depth, 0.0, MAX_DEPTH - 0.01))

    # Is depth ki layer dhundo
    name, t_top, t_bot, top, bottom = LAYERS[-1][0], LAYERS[-1][3], LAYERS[-1][4], LAYERS[-1][1], LAYERS[-1][2]
    for n, tp, bt, tt, tb in LAYERS:
        if tp <= depth < bt:
            name, top, bottom, t_top, t_bot = n, tp, bt, tt, tb
            break

    # Layer ke andar temperature smoothly badalti hai
    frac = (depth - top) / (bottom - top)
    temperature = t_top + frac * (t_bot - t_top)

    pressure_mpa = 1025.0 * 9.81 * depth / 1e6 + 0.101    # MPa (hawa ka 1 atm shamil)
    density = 1025.0 + 0.0045 * depth                      # kg/m3, gehrai ke saath thora barhti hai
    current = 1.5 * np.exp(-depth / 800.0) + 0.05          # satah par tez, neeche kam

    return {
        "layer": name,
        "density": density,
        "current": current,
        "pressure_mpa": pressure_mpa,
        "temperature": temperature,
    }


if __name__ == "__main__":
    # Test: is file ko akele chalao to har layer ka sample dikhega
    for d in [0, 100, 500, 2000, 5000, 7000, 10000]:
        s = ocean_state(d)
        print(f"{d:6d} m | {s['layer']:<14} | {s['pressure_mpa']:7.1f} MPa | {s['temperature']:4.1f} C")