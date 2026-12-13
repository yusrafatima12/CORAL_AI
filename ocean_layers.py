import numpy as np

g = 9.81

# (naam, shuru depth m, aakhir depth m, roshni, current multiplier)
# NOAA/WHOI ki 5 standard zones ko 7 layers mein baanta gaya hai.
# Current ke numbers hamari simulation ki ASSUMPTION hain.
LAYERS = [
    ("1. Surface Layer (0-50 m)",           0,     50,    "bright", 1.00),
    ("2. Epipelagic - Sunlight (50-200 m)", 50,    200,   "dim",    0.80),
    ("3. Mesopelagic - Twilight",           200,   1000,  "faint",  0.50),
    ("4. Bathypelagic - Midnight",          1000,  4000,  "none",   0.30),
    ("5. Abyssopelagic - Abyss",            4000,  6000,  "none",   0.15),
    ("6. Hadalpelagic - Upper",             6000,  9000,  "none",   0.08),
    ("7. Hadal Trench (9-11 km)",           9000,  11000, "none",   0.05),
]

def get_layer(depth):
    for layer in LAYERS:
        if layer[1] <= depth < layer[2]:
            return layer
    return LAYERS[-1]

def ocean_state(depth):
    name, top, bottom, light, current = get_layer(depth)
    density = 1025 + 0.0025 * depth
    pressure_mpa = (101325 + density * g * depth) / 1e6
    temperature = 2 + 26 * np.exp(-depth / 500)
    return {"layer": name, "density": density, "pressure_mpa": pressure_mpa,
            "temperature": temperature, "light": light, "current": current}
