import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium

## laskenta.py migratoitu gibniin koska streamlit url toimii paremmin yhdesta .py tiedostosta##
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

BASE_URL = "https://raw.githubusercontent.com/TTEVAR/MaFYproj/refs/heads/main/"
ACC_URL = BASE_URL + "Linear_Acceleration.csv"
GPS_URL = BASE_URL + "Location.csv"

st.set_page_config(page_title="Päivän liikunta", layout="centered")

@st.cache_data
def lataa(url):
    return lue_data(url)

acc = lataa(ACC_URL)
gps = lataa(GPS_URL)

t_acc = acc[etsi_sarake(acc, "time")].to_numpy()
a_y = acc[etsi_sarake(acc, "acceleration", "y")].to_numpy()
t_gps = gps[etsi_sarake(gps, "time")].to_numpy()
lat = gps[etsi_sarake(gps, "latitude")].to_numpy()
lon = gps[etsi_sarake(gps, "longitude")].to_numpy()
nopeus = gps[etsi_sarake(gps, "velocity")].to_numpy()

dt = np.mean(np.diff(t_acc))
fs = 1.0 / dt
kesto = t_acc[-1] - t_acc[0]

a_y_suod = suodata(a_y, fs)
askelia_suodatus = askeleet_suodatuksella(a_y_suod)

taajuudet, teho = tehospektri(a_y, dt)
f_askel, askelia_fourier = askeleet_fourierilla(a_y, dt)

matka_m = kokonaismatka(lat, lon)
kesto_gps = float(t_gps[-1] - t_gps[0])
keskinopeus = matka_m / kesto_gps if kesto_gps > 0 else 0.0
if askelia_suodatus > 0:
    askelpituus_cm = matka_m / askelia_suodatus * 100
else:
    askelpituus_cm = 0.0

st.title("Päivän liikunta")
st.write("Askelmäärä laskettuna suodatuksen avulla:", f"`{askelia_suodatus:.1f}`", "askelta")
st.write("Askelmäärä laskettuna Fourier-analyysin avulla:", f"`{askelia_fourier:.1f}`", "askelta")
st.write("Keskinopeus:", f"`{keskinopeus:.1f}`", "m/s")
st.write("Kokonaismatka:", f"`{matka_m / 1000:.2f}`", "km")
st.write(f"Askelpituus on {askelpituus_cm:.0f} cm")

st.header("Suodatettu kiihtyvyysdatan y-komponentti")
df_suod = pd.DataFrame({"Suodatettu a_y (m/s^2)": a_y_suod}, index=t_acc - t_acc[0])
st.line_chart(df_suod, x_label="Aika [s]", y_label="Suodatettu a_y (m/s^2)")

st.header("Tehospektri")
df_spektri = pd.DataFrame({"Teho": teho}, index=taajuudet)
st.line_chart(df_spektri, x_label="Taajuus [Hz]", y_label="Teho")
st.caption(f"Voimakkain huippu: {f_askel:.2f} Hz (askeltaajuus)")

st.header("Karttakuva")
kartta = folium.Map(location=[float(np.mean(lat)), float(np.mean(lon))], zoom_start=15)
folium.PolyLine(list(zip(lat, lon)), color="blue", weight=4).add_to(kartta)
kartta.fit_bounds([[float(lat.min()), float(lon.min())], [float(lat.max()), float(lon.max())]])
st_folium(kartta, width=700, height=650, returned_objects=[])
