import numpy as np
import pandas as pd

def etsi_sarake(df, *avainsanat):
    for col in df.columns:
        nimi = col.lower()
        if all(a.lower() in nimi for a in avainsanat):
            return col
    raise KeyError(f"Saraketta {avainsanat} ei löytynyt: {list(df.columns)}")

def lue_data(url):
    return pd.read_csv(url)

def suodata(signaali, fs, ikkuna_s=0.2):
    y = signaali - np.mean(signaali)
    n = max(3, int(round(ikkuna_s * fs)))
    ydin = np.ones(n) / n
    return np.convolve(y, ydin, mode="same")

def askeleet_suodatuksella(suodatettu):
    ylityksia = (suodatettu[:-1] < 0) & (suodatettu[1:] >= 0)
    return int(np.sum(ylityksia))

def tehospektri(signaali, dt):
    y = signaali - np.mean(signaali)
    N = len(y)
    F = np.fft.rfft(y)
    taajuudet = np.fft.rfftfreq(N, d=dt)
    teho = np.abs(F) ** 2 / N
    return taajuudet, teho


def askeleet_fourierilla(signaali, dt , ikkuna_s=10.0, f_min=0.5, f_max=4.0):
    signaali = np.asarray(signaali)
    n = int(round(ikkuna_s / dt))

    if len(signaali) < n:
        n = len(signaali)

    if n < 2:
        return 0.0, 0

    kpl = len(signaali) // n
    if kpl == 0:
        return 0.0, 0

    voimakkaimmat_taajuudet = []

    for i in range(kpl):
        pala = signaali[i * n:(i + 1) * n]
        taajuudet, teho = tehospektri(pala, dt)
        alue = (taajuudet >= f_min) & (taajuudet <= f_max)

        if not np.any(alue):
            continue

        alue_taajuudet = taajuudet[alue]
        alue_teho = teho[alue]
        f = alue_taajuudet[np.argmax(alue_teho)]
        voimakkaimmat_taajuudet.append(f)

    if not voimakkaimmat_taajuudet:
        return 0.0, 0

    keskitaajuus = float(np.mean(voimakkaimmat_taajuudet))
    kesto = len(signaali) * dt
    askelia = int(round(keskitaajuus * kesto))

    return keskitaajuus, askelia



def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = phi2 - phi1
    dlambda = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def kokonaismatka(lat, lon):
    return float(np.sum(haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])))
